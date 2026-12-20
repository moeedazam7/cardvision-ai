"""Centring analysis on a perspective-corrected card.

Method
------
For each side, many scanlines are cast inward from the outer edge across the
central 60% of that side. Along each scanline we measure the Lab colour
distance to a *border reference colour* sampled from a thin strip just inside
the edge. The inner (artwork) border is the first position where the distance
exceeds a threshold and stays above it for a few pixels. The per-side width is
the median over scanlines.

Reliability is not assumed. Each side reports:

* ``found_frac``  - fraction of scanlines where a transition was found,
* ``spread_px``   - median absolute deviation of the transition positions,
* ``confidence``  - combination of the two.

If any side is unreliable the result is flagged and **no ratio is reported as
trustworthy**: full-art, borderless or textured-border cards will typically be
flagged rather than given an invented measurement. Graders can override the
widths manually.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

SIDES = ("left", "right", "top", "bottom")


@dataclass
class SideMeasure:
    width_px: float | None
    found_frac: float
    spread_px: float
    confidence: float


@dataclass
class Centring:
    sides: dict[str, SideMeasure]
    reliable: bool
    lr: tuple[float, float] | None = None     # e.g. (55.0, 45.0) percent
    tb: tuple[float, float] | None = None
    notes: list[str] = field(default_factory=list)
    manual: bool = False

    def widths(self) -> dict[str, float | None]:
        return {k: v.width_px for k, v in self.sides.items()}

    def to_dict(self) -> dict:
        return {
            "reliable": self.reliable, "manual": self.manual,
            "left_right": self.lr, "top_bottom": self.tb,
            "sides": {k: {"width_px": None if v.width_px is None else round(v.width_px, 2),
                          "found_frac": round(v.found_frac, 3), "spread_px": round(v.spread_px, 2),
                          "confidence": round(v.confidence, 3)} for k, v in self.sides.items()},
            "notes": self.notes,
        }


def _profiles(lab: np.ndarray, side: str, depth: int, band=(0.2, 0.8), n=60) -> np.ndarray:
    """Return n x depth array of Lab pixels along scanlines going inward from `side`."""
    h, w = lab.shape[:2]
    if side == "left":
        idx = np.linspace(band[0] * h, band[1] * h, n).astype(int)
        return lab[idx, :depth]
    if side == "right":
        idx = np.linspace(band[0] * h, band[1] * h, n).astype(int)
        return lab[idx, ::-1][:, :depth]
    if side == "top":
        idx = np.linspace(band[0] * w, band[1] * w, n).astype(int)
        return lab[:depth, idx].transpose(1, 0, 2)
    idx = np.linspace(band[0] * w, band[1] * w, n).astype(int)
    return lab[::-1][:depth, idx].transpose(1, 0, 2)


def measure_side(lab: np.ndarray, side: str, thresh: float = 18.0, run: int = 4) -> SideMeasure:
    h, w = lab.shape[:2]
    dim = w if side in ("left", "right") else h
    depth = int(0.30 * dim)
    prof = _profiles(lab, side, depth)                     # n x depth x 3
    ref0, ref1 = max(2, int(0.008 * dim)), max(4, int(0.02 * dim))
    ref = np.median(prof[:, ref0:ref1].reshape(-1, 3), axis=0)
    dist = np.linalg.norm(prof - ref, axis=2)              # n x depth
    dist = cv2.blur(dist.astype(np.float32), (3, 1))       # smooth along scanline
    above = dist > thresh
    # require `run` consecutive pixels above threshold to reject print noise / specks
    kernel = np.ones(run, np.float32)
    runs = np.apply_along_axis(lambda r: np.convolve(r, kernel, "valid"), 1, above.astype(np.float32))
    pos = []
    for row, d in zip(runs, dist):
        hits = np.nonzero(row[ref1:] >= run)[0]
        if not len(hits):
            pos.append(np.nan)
            continue
        i = int(hits[0] + ref1)
        # sub-pixel: the edge is where the profile crosses half-way between the border level and
        # the level just inside the artwork (first-above-threshold is biased towards the border)
        base = float(np.median(d[ref0:ref1]))
        plateau = float(np.median(d[i + run:i + run + 4])) if i + run + 4 <= len(d) else float(d[i])
        half = (base + plateau) / 2
        j = i
        while j > ref1 and d[j - 1] >= half:
            j -= 1
        while j < len(d) - 1 and d[j] < half:
            j += 1
        lo, hi = d[j - 1], d[j]
        frac = (half - lo) / (hi - lo) if hi > lo else 0.0
        # +0.5: profile samples are pixel centres; a border of width w ends at coordinate w
        pos.append(j - 1 + float(np.clip(frac, 0, 1)) + 0.5)
    pos = np.array(pos, float)
    found = ~np.isnan(pos)
    found_frac = float(found.mean())
    if found.sum() < 5:
        return SideMeasure(None, found_frac, float("inf"), 0.0)
    p = pos[found]
    med = float(np.median(p))
    spread = float(np.median(np.abs(p - med)))
    conf = found_frac * float(np.exp(-spread / (0.006 * dim)))
    return SideMeasure(med, found_frac, spread, conf)


def ratio(a: float, b: float) -> tuple[float, float]:
    s = a + b
    return (round(100 * a / s, 1), round(100 * b / s, 1)) if s > 0 else (50.0, 50.0)


def analyse_centring(card_bgr: np.ndarray, min_conf: float = 0.55) -> Centring:
    lab = cv2.cvtColor(cv2.GaussianBlur(card_bgr, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    sides = {s: measure_side(lab, s) for s in SIDES}
    notes = []
    weak = [s for s, m in sides.items() if m.width_px is None or m.confidence < min_conf]
    if weak:
        notes.append("No reliable artwork border on: " + ", ".join(weak) +
                     ". The card may be full-art/borderless or the border may be textured; "
                     "centring is not reported as reliable. Adjust widths manually if a border exists.")
    c = Centring(sides, reliable=not weak, notes=notes)
    if all(m.width_px is not None for m in sides.values()):
        c.lr = ratio(sides["left"].width_px, sides["right"].width_px)
        c.tb = ratio(sides["top"].width_px, sides["bottom"].width_px)
        # implausible geometry: an inner frame that leaves almost no artwork
        w, h = card_bgr.shape[1], card_bgr.shape[0]
        if sides["left"].width_px + sides["right"].width_px > 0.5 * w or \
                sides["top"].width_px + sides["bottom"].width_px > 0.5 * h:
            c.reliable = False
            c.notes.append("Detected borders cover more than half the card: treating as unreliable.")
    return c


def manual_centring(widths: dict[str, float]) -> Centring:
    sides = {s: SideMeasure(float(widths[s]), 1.0, 0.0, 1.0) for s in SIDES}
    return Centring(sides, True, ratio(widths["left"], widths["right"]),
                    ratio(widths["top"], widths["bottom"]), ["Border widths set manually by reviewer."],
                    manual=True)


def draw_centring(card_bgr: np.ndarray, c: Centring) -> np.ndarray:
    out = card_bgr.copy()
    h, w = out.shape[:2]
    wd = c.widths()
    col = (0, 220, 120) if c.reliable else (0, 160, 255)
    if wd["left"] is not None:
        cv2.line(out, (int(wd["left"]), 0), (int(wd["left"]), h), col, 2)
    if wd["right"] is not None:
        cv2.line(out, (int(w - wd["right"]), 0), (int(w - wd["right"]), h), col, 2)
    if wd["top"] is not None:
        cv2.line(out, (0, int(wd["top"])), (w, int(wd["top"])), col, 2)
    if wd["bottom"] is not None:
        cv2.line(out, (0, int(h - wd["bottom"])), (w, int(h - wd["bottom"])), col, 2)
    # measurement arrows at mid-lines
    for s in SIDES:
        v = wd[s]
        if v is None:
            continue
        if s == "left":
            p0, p1 = (0, h // 2), (int(v), h // 2)
        elif s == "right":
            p0, p1 = (w - 1, h // 2), (int(w - v), h // 2)
        elif s == "top":
            p0, p1 = (w // 2, 0), (w // 2, int(v))
        else:
            p0, p1 = (w // 2, h - 1), (w // 2, int(h - v))
        cv2.arrowedLine(out, p0, p1, (255, 80, 255), 2, tipLength=0.25)
        cv2.arrowedLine(out, p1, p0, (255, 80, 255), 2, tipLength=0.25)
    return out
