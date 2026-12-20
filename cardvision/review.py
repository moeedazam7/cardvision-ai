"""SQLite persistence for human review records.

Automated findings and human decisions are stored in separate columns so the
audit trail always shows what the system proposed versus what the grader
confirmed. The final grade is only ever written from human input.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id              TEXT PRIMARY KEY,
    created_utc     TEXT NOT NULL,
    reviewer        TEXT,
    card_label      TEXT,
    automated_json  TEXT NOT NULL,   -- everything the system produced, unmodified
    human_json      TEXT NOT NULL,   -- reviewer decisions per finding + corrections
    notes           TEXT,
    final_grade     TEXT,            -- human-assigned only
    software_version TEXT
);
"""

VALID_DECISIONS = {"accepted", "rejected", "corrected", "candidate"}


class ReviewStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self):
        return sqlite3.connect(self.path)

    def save(self, automated: dict, human: dict, reviewer: str, card_label: str, notes: str,
             final_grade: str | None, version: str) -> str:
        for f in human.get("findings", []):
            if f.get("status") not in VALID_DECISIONS:
                raise ValueError(f"invalid decision {f.get('status')!r}")
        rid = uuid.uuid4().hex[:12]
        with self._conn() as c:
            c.execute("INSERT INTO inspections VALUES (?,?,?,?,?,?,?,?,?)",
                      (rid, datetime.now(timezone.utc).isoformat(timespec="seconds"), reviewer, card_label,
                       json.dumps(automated), json.dumps(human), notes, final_grade, version))
        return rid

    def list(self, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            c.row_factory = sqlite3.Row
            rows = c.execute("SELECT id, created_utc, reviewer, card_label, final_grade FROM inspections "
                             "ORDER BY created_utc DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def get(self, rid: str) -> dict | None:
        with self._conn() as c:
            c.row_factory = sqlite3.Row
            r = c.execute("SELECT * FROM inspections WHERE id = ?", (rid,)).fetchone()
        if r is None:
            return None
        d = dict(r)
        d["automated"] = json.loads(d.pop("automated_json"))
        d["human"] = json.loads(d.pop("human_json"))
        return d
