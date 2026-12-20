"""Render the README pipeline figure from a bundled sample: python scripts/make_figures.py"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cardvision.centering import draw_centring  # noqa: E402
from cardvision.defects import draw_defects  # noqa: E402
from cardvision.detection import draw_outline  # noqa: E402
from cardvision.pipeline import analyse_side  # noqa: E402


def panel(img: np.ndarray, title: str, h: int = 520) -> np.ndarray:
    s = h / img.shape[0]
    im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    bar = np.full((44, im.shape[1], 3), 243, np.uint8)
    cv2.putText(bar, title, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (48, 37, 28), 2, cv2.LINE_AA)
    return np.vstack([bar, im])


def main() -> None:
    out = ROOT / "docs" / "img"
    out.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(ROOT / "data" / "samples" / "sample_05_multi_defect_front.jpg"))
    r = analyse_side(img)
    gap = np.full((564, 12, 3), 243, np.uint8)
    row = [panel(draw_outline(r.original, r.corners), "1 detected outline"), gap,
           panel(r.card_norm, "2 perspective corrected"), gap,
           panel(draw_centring(r.card_norm, r.centring), "3 centring"), gap,
           panel(draw_defects(r.card_norm, r.defects.candidates), "4 candidate defects")]
    cv2.imwrite(str(out / "pipeline.png"), np.hstack(row))
    print("wrote docs/img/pipeline.png")


if __name__ == "__main__":
    main()
