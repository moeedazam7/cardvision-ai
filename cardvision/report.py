"""Structured inspection report: JSON document and a PDF rendering of it."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import cv2
import numpy as np
from PIL import Image

from . import __version__

DISCLAIMER = ("Research prototype. Automated outputs are candidate measurements and candidate defects for "
              "human review; they are not a grade and not authentication. The final grade is assigned by the "
              "human reviewer.")


def build_report(automated: dict, human: dict, reviewer: str, notes: str, final_grade: str | None,
                 label: str, record_id: str | None = None) -> dict:
    return {
        "schema": "cardvision.inspection/v1",
        "software_version": __version__,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "record_id": record_id,
        "card_label": label,
        "automated_findings": automated,
        "human_review": {"reviewer": reviewer, "decisions": human, "notes": notes, "final_grade": final_grade},
        "disclaimer": DISCLAIMER,
    }


def to_json(report: dict) -> bytes:
    return json.dumps(report, indent=2, default=str).encode()


def _latin1(s) -> str:
    return str(s).replace("\u2013", "-").replace("\u2014", "-").encode("latin-1", "replace").decode("latin-1")


def _pil(img_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def to_pdf(report: dict, images: dict[str, np.ndarray] | None = None) -> bytes:
    from fpdf import FPDF

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 9, "CardVision AI - Inspection Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 5, _latin1(f"Generated {report['generated_utc']}  |  v{report['software_version']}  |  "
                           f"record {report.get('record_id') or '-'}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    hr = report["human_review"]
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, _latin1(f"Card: {report['card_label']}"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 7, _latin1(f"Final grade (human-assigned): {hr['final_grade'] or 'not assigned'}   "
                           f"Reviewer: {hr['reviewer'] or '-'}"), new_x="LMARGIN", new_y="NEXT")

    if images:
        y = pdf.get_y() + 2
        x = 10
        for cap, im in list(images.items())[:3]:
            w = 60
            h = w * im.shape[0] / im.shape[1]
            pdf.image(_pil(im), x=x, y=y, w=w)
            pdf.set_xy(x, y + h + 1)
            pdf.set_font("Helvetica", "", 8)
            pdf.cell(w, 4, _latin1(cap))
            x += w + 3
        pdf.set_xy(10, y + 60 * 880 / 630 + 7)

    auto = report["automated_findings"]
    for side, data in auto.get("sides", {}).items():
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, _latin1(f"{side.title()} - automated measurements"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        det = data.get("detection", {})
        pdf.multi_cell(0, 5, _latin1(f"Detection: method={det.get('method')} confidence={det.get('confidence')} "
                                     f"manual_corners={det.get('manual')}"), new_x="LMARGIN", new_y="NEXT")
        c = data.get("centring")
        if c:
            rel = "reliable" if c["reliable"] else "NOT reliable"
            pdf.multi_cell(0, 5, _latin1(f"Centring ({rel}{', manual' if c['manual'] else ''}): L/R {c['left_right']}  "
                                         f"T/B {c['top_bottom']}  widths(px) " +
                                         ", ".join(f"{k}={v['width_px']}" for k, v in c['sides'].items())),
                           new_x="LMARGIN", new_y="NEXT")
            for n in c.get("notes", []):
                pdf.multi_cell(0, 5, _latin1(f"  note: {n}"), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Candidate defects and reviewer decisions", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    findings = hr["decisions"].get("findings", [])
    if not findings:
        pdf.cell(0, 5, "No candidate defects were proposed.", new_x="LMARGIN", new_y="NEXT")
    for f in findings:
        pdf.multi_cell(0, 5, _latin1(f"[{f['status'].upper()}] {f['side']} {f['id']} {f['kind']} @ {f['location']} "
                                     f"bbox={f['bbox']} score={f['score']}"
                                     + (f"  -> corrected: {f['correction']}" if f.get('correction') else "")),
                       new_x="LMARGIN", new_y="NEXT")
    md = auto.get("metadata")
    if md:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, "OCR metadata (automated)", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        for k in ("name", "number", "year"):
            v = md.get(k)
            pdf.cell(0, 5, _latin1(f"{k}: {v['value']} (conf {v['confidence']})" if v else f"{k}: not found"),
                     new_x="LMARGIN", new_y="NEXT")
    sim = auto.get("similarity")
    if sim:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, "Visual similarity (retrieval only - not authentication)", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        for m in sim:
            pdf.cell(0, 5, _latin1(f"{m['name']}: cosine {m['similarity']:.3f}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Reviewer notes", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(0, 5, _latin1(hr["notes"] or "-"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 8)
    pdf.multi_cell(0, 4, _latin1(report["disclaimer"]), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
