"""Run the unchanged pipeline on real, openly licensed photographs (data/real/).

    python scripts/evaluate_real.py [--models]

There is no verified ground truth for these images, so this script reports only what the
pipeline produced (detection confidence, flags, measurements, candidate counts, OCR text)
and renders an annotated sheet per image to docs/real/ for human visual review. The
qualitative verdicts in docs/REAL_WORLD.md were made by looking at those sheets.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cardvision.centering import draw_centring  # noqa: E402
from cardvision.defects import draw_defects  # noqa: E402
from cardvision.detection import draw_outline  # noqa: E402
from cardvision.pipeline import analyse_side  # noqa: E402

REAL = ROOT / "data" / "real"
OUT = ROOT / "docs" / "real"


def panel(img: np.ndarray, h: int = 420) -> np.ndarray:
    s = h / img.shape[0]
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {m["file"]: m for m in json.loads((REAL / "manifest.json").read_text())}
    rows, thumbs = [], []
    for f in sorted(manifest):
        img = cv2.imread(str(REAL / f))
        t0 = time.perf_counter()
        r = analyse_side(img)
        row = {"file": f, "title": manifest[f]["title"], "license": manifest[f]["license"],
               "size": list(img.shape[1::-1]), "detection_conf": round(r.detection.confidence, 3),
               "method": r.detection.method, "scores": r.detection.scores, "notes": r.detection.notes,
               "flagged": not r.detection.ok}
        tiles = [panel(draw_outline(img, r.corners) if r.corners is not None else img)]
        if r.card is not None:
            row["centring"] = {"reliable": r.centring.reliable, "lr": r.centring.lr, "tb": r.centring.tb}
            row["defect_candidates"] = {k: sum(c.kind == k for c in r.defects.candidates)
                                        for k in ("corner_wear", "edge_whitening", "surface_scratch")}
            row["defect_limitations"] = r.defects.limitations[:-1]
            tiles += [panel(draw_centring(r.card_norm, r.centring)),
                      panel(draw_defects(r.card_norm, r.defects.candidates))]
            if a.models:
                from cardvision.ocr import run_ocr
                md = run_ocr(r.card_norm)
                row["ocr"] = {"name": md.name, "number": md.number, "year": md.year,
                              "tokens": [t.text for t in md.tokens][:12]}
        row["seconds"] = round(time.perf_counter() - t0, 2)
        sep = np.full((420, 8, 3), 255, np.uint8)
        sheet = tiles[0]
        for t in tiles[1:]:
            sheet = np.hstack([sheet, sep, t])
        cv2.imwrite(str(OUT / f.replace(".png", ".jpg")), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append(row)
        k = min(300 / tiles[0].shape[0], 320 / tiles[0].shape[1])
        t = cv2.resize(tiles[0], None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        t = cv2.copyMakeBorder(t, 26, 300 - t.shape[0], 0, 320 - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
        label = f"{f[5:7]}  conf {row['detection_conf']:.2f}" + ("  FLAGGED" if row["flagged"] else "")
        cv2.rectangle(t, (0, 0), (t.shape[1], 26), (255, 255, 255), -1)
        cv2.putText(t, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200) if row["flagged"] else (0, 120, 0), 1, cv2.LINE_AA)
        thumbs.append(t)
        print(f, row["detection_conf"], row.get("centring"), row.get("defect_candidates"), row.get("ocr", {}).get("name"))
    # overview grid used in README and docs/REAL_WORLD.md
    cols = 6
    cells = [cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in thumbs]
    cells += [np.full_like(cells[0], 255)] * (-len(cells) % cols)
    grid = np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])
    cv2.imwrite(str(ROOT / "docs" / "img" / "real_overview.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    (OUT / "results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
