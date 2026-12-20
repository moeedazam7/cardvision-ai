"""Candidate defect detection on a perspective-corrected card (classical CV).

Everything returned here is a *candidate* for human inspection, never a
confirmed defect. Three detectors are implemented:

corner_wear
    In each corner zone (inside the nominal rounded-corner outline, eroded to
    avoid background leakage) count "whitened" pixels: high Lab lightness,
    low chroma, and far (Delta E) from the side's printed border colour.
edge_whitening
    The same whitening test along a thin strip on each edge (excluding the
    corner zones). Whitened pixels are grouped into connected components and
    merged along the edge direction.
surface_scratch
    Morphological white top-hat on luminance isolates bright structures thinner
    than the kernel. A robust threshold (median + k * MAD, with an absolute
    floor) is applied, and components are kept only if they are long and thin
    (minAreaRect long side / short side), which is the geometry of a scratch.

Known limitations (also surfaced in the UI): whitening tests cannot work when
the printed border is itself white/very light; bright thin artwork (text
strokes, hairlines, holo foil sparkle) produces false surface candidates; dark
scratches, dents and creases are not modelled; image resolution limits the
smallest detectable defect to a few card pixels (~0.3 mm at 630 px width).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

from .synthetic import CORNER_RADIUS, rounded_mask


@dataclass
class Candidate:
    id: str
    kind: str
    location: str
    bbox: tuple[int, int, int, int]       # x, y, w, h in card px
    score: float                          # 0..1 heuristic strength, NOT a probability
    evidence: str
    status: str = "candidate"             # candidate | accepted | rejected | corrected

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bbox"] = [int(v) for v in self.bbox]
        d["score"] = round(float(self.score), 3)
        return d


@dataclass
class DefectReport:
    candidates: list[Candidate]
    limitations: list[str] = field(default_factory=list)


def _whitened(lab: np.ndarray, ref: np.ndarray, max_chroma=22, min_de=28) -> np.ndarray:
    """Exposed card stock: near-neutral, not dark, and clearly unlike the printed border.

    Lightness is judged relative to the border reference rather than absolutely, so an uneven
    lighting gradient that darkens one corner does not hide whitening there."""
    L = lab[..., 0]
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    de = np.linalg.norm(lab - ref, axis=2)
    min_l = max(130.0, float(ref[0]) - 30.0)
    return (L >= min_l) & (chroma <= max_chroma) & (de >= min_de)


def _side_refs(lab: np.ndarray) -> dict[str, np.ndarray]:
    h, w = lab.shape[:2]
    a, b = 8, 16
    return {
        "left": np.median(lab[int(.2 * h):int(.8 * h), a:b].reshape(-1, 3), axis=0),
        "right": np.median(lab[int(.2 * h):int(.8 * h), w - b:w - a].reshape(-1, 3), axis=0),
        "top": np.median(lab[a:b, int(.2 * w):int(.8 * w)].reshape(-1, 3), axis=0),
        "bottom": np.median(lab[h - b:h - a, int(.2 * w):int(.8 * w)].reshape(-1, 3), axis=0),
    }


def detect_defects(card_bgr: np.ndarray, erode_px: int = 1) -> DefectReport:
    h, w = card_bgr.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(card_bgr, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    mask = rounded_mask(w, h, CORNER_RADIUS)
    # borderValue=0 so erosion also trims the image boundary (where background can leak in
    # through a 1-2 px detection error); OpenCV's default border would leave it untouched.
    mask = cv2.erode(mask, np.ones((2 * erode_px + 1,) * 2, np.uint8), borderValue=0) > 0
    # distance (px) from the nominal rounded outline, used to keep corner/edge tests on the
    # outermost band of the card instead of reaching into the artwork
    dist_out = cv2.distanceTransform(rounded_mask(w, h, CORNER_RADIUS), cv2.DIST_L2, 5)
    refs = _side_refs(lab)
    cands: list[Candidate] = []
    lim: list[str] = []

    light = [s for s, r in refs.items() if r[0] > 170 and np.hypot(r[1] - 128, r[2] - 128) < 22]
    if light:
        lim.append("Border is white/very light on " + ", ".join(light) +
                   ": edge and corner whitening cannot be separated from the printed border there.")

    # ---- corners -------------------------------------------------------------
    cz = int(CORNER_RADIUS * 1.6)
    band = 14  # px from the card outline examined for wear (~1.4 mm at 630 px width)
    corners = {"top_left": (0, 0, "left", "top"), "top_right": (w - cz, 0, "right", "top"),
               "bottom_right": (w - cz, h - cz, "right", "bottom"),
               "bottom_left": (0, h - cz, "left", "bottom")}
    for name, (x, y, s1, s2) in corners.items():
        if s1 in light or s2 in light:
            continue
        roi = lab[y:y + cz, x:x + cz]
        m = mask[y:y + cz, x:x + cz] & (dist_out[y:y + cz, x:x + cz] <= band)
        ref = (refs[s1] + refs[s2]) / 2
        wh = _whitened(roi, ref) & m
        frac = wh.sum() / max(m.sum(), 1)
        if frac > 0.03 and wh.sum() >= 15:
            ys, xs = np.nonzero(wh)
            bb = (x + int(xs.min()), y + int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1)
            cands.append(Candidate("", "corner_wear", name, bb, min(1.0, frac / 0.25),
                                   f"{frac:.1%} of corner zone is whitened (light, low-chroma, "
                                   f"far from border colour)"))

    # ---- edges ---------------------------------------------------------------
    depth = 10
    for side in ("left", "right", "top", "bottom"):
        if side in light:
            continue
        strip = np.zeros((h, w), bool)
        if side == "left":
            strip[cz:h - cz, :depth] = True
        elif side == "right":
            strip[cz:h - cz, w - depth:] = True
        elif side == "top":
            strip[:depth, cz:w - cz] = True
        else:
            strip[h - depth:, cz:w - cz] = True
        wh = (_whitened(lab, refs[side]) & strip & mask).astype(np.uint8)
        k = (1, 61) if side in ("left", "right") else (61, 1)   # (width, height): merge specks along the edge
        merged = cv2.morphologyEx(wh, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, k))
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(merged)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            px = int((wh[lbl == i]).sum())
            if px < 12:
                continue
            length = max(bw, bh)
            cands.append(Candidate("", "edge_whitening", side, (int(x), int(y), int(bw), int(bh)),
                                   min(1.0, px / 150), f"{px} whitened px over {length} px of the {side} edge"))

    # ---- surface -------------------------------------------------------------
    L = lab[..., 0].astype(np.uint8)
    # 7 px kernel: keeps hairline scratches (1-3 px) but ignores printed strips >= ~7 px wide
    th = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    interior = cv2.erode(mask.astype(np.uint8), np.ones((31, 31), np.uint8), borderValue=0) > 0
    vals = th[interior].astype(np.float32)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) + 1e-6
    # hysteresis: strong seeds (t) grown through weaker connected response (t_lo), so a
    # scratch crossing light artwork is not broken into short pieces
    t = max(25.0, med + 10 * 1.4826 * mad)
    t_lo = max(10.0, med + 4 * 1.4826 * mad)
    low = ((th > t_lo) & interior).astype(np.uint8)
    low = cv2.morphologyEx(low, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(low)
    strong = np.zeros(n, bool)
    strong[np.unique(lbl[(th > t) & interior])] = True
    for i in range(1, n):
        if not strong[i] or stats[i, cv2.CC_STAT_AREA] < 25:
            continue
        pts = np.column_stack(np.nonzero(lbl == i)[::-1]).astype(np.float32)
        (_, _), (rw, rh), ang = cv2.minAreaRect(pts)
        long_, short_ = max(rw, rh), max(min(rw, rh), 1.0)
        if long_ < 40 or long_ / short_ < 6:
            continue
        # shortcut: long lines within 2 deg of horizontal/vertical are treated as printed frame
        # lines; a perfectly axis-aligned scratch would be missed. Replace with a reference-image
        # difference once a matched reference scan is available (see roadmap).
        if min(ang % 90, 90 - ang % 90) < 2.0:
            continue
        x, y, bw, bh = stats[i, :4]
        strength = float(th[lbl == i].mean())
        cands.append(Candidate("", "surface_scratch", "surface", (int(x), int(y), int(bw), int(bh)),
                               min(1.0, strength / 80),
                               f"thin bright line {long_:.0f}x{short_:.0f} px, top-hat {strength:.0f} "
                               f"(threshold {t:.0f})"))

    lim.append("Surface candidates come from a brightness top-hat filter: bright thin artwork (text, "
               "hairlines, foil) can trigger false candidates; dark scratches, dents and creases are not "
               "modelled.")
    for i, c in enumerate(cands, 1):
        c.id = f"D{i:02d}"
    return DefectReport(cands, lim)


KIND_COLOURS = {"corner_wear": (0, 90, 255), "edge_whitening": (255, 160, 0), "surface_scratch": (220, 0, 220)}


def draw_defects(card_bgr: np.ndarray, cands: list[Candidate]) -> np.ndarray:
    out = card_bgr.copy()
    for c in cands:
        if c.status == "rejected":
            continue
        x, y, bw, bh = c.bbox
        col = KIND_COLOURS.get(c.kind, (0, 255, 255))
        pad = 6
        thick = 3 if c.status in ("accepted", "corrected") else 2
        cv2.rectangle(out, (x - pad, y - pad), (x + bw + pad, y + bh + pad), col, thick, cv2.LINE_AA)
        cv2.putText(out, c.id, (max(0, x - pad), max(12, y - pad - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    col, 2, cv2.LINE_AA)
    return out


def zoom(card_bgr: np.ndarray, bbox, pad: int = 20, size: int = 240) -> np.ndarray:
    x, y, bw, bh = bbox
    h, w = card_bgr.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    crop = card_bgr[y0:y1, x0:x1]
    s = size / max(crop.shape[:2])
    return cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-9)
