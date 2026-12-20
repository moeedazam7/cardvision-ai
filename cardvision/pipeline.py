"""End-to-end analysis of one card side. Heavy models (OCR, CLIP) are optional."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .centering import Centring, analyse_centring
from .defects import DefectReport, detect_defects
from .detection import Detection, detect_card, normalise, warp_card


@dataclass
class SideResult:
    original: np.ndarray
    detection: Detection
    corners: np.ndarray | None
    card: np.ndarray | None              # perspective-corrected (raw colours, used for measurement)
    card_norm: np.ndarray | None         # white-balanced + CLAHE (for display / OCR)
    centring: Centring | None
    defects: DefectReport | None
    timings: dict = field(default_factory=dict)


def analyse_side(img: np.ndarray, corners: np.ndarray | None = None) -> SideResult:
    """Detect (unless `corners` is given by a reviewer), warp, measure centring and defects."""
    t = {}
    t0 = time.perf_counter()
    det = detect_card(img)
    t["detect_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    use = corners if corners is not None else det.corners
    if use is None:
        return SideResult(img, det, None, None, None, None, None, t)
    t0 = time.perf_counter()
    card = warp_card(img, use)
    norm = normalise(card)
    t["warp_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    t0 = time.perf_counter()
    cen = analyse_centring(card)
    t["centring_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    t0 = time.perf_counter()
    dfx = detect_defects(card)
    t["defects_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    return SideResult(img, det, np.asarray(use, np.float32), card, norm, cen, dfx, t)
