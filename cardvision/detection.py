"""Card detection, perspective correction and normalisation (classical OpenCV).

Pipeline
--------
1. Two independent segmentation strategies produce candidate card contours:
   * ``background``: model the background colour from the photo's outer frame
     (median Lab), threshold the colour-distance map with Otsu, clean up with
     morphology and keep the largest component.
   * ``edges``: Canny on a CLAHE-equalised luminance channel, morphological
     closing, external contours.
2. Each contour is reduced to a quadrilateral. Because real cards have rounded
   corners, ``approxPolyDP`` vertices sit *inside* the true corner. We refine:
   contour points are assigned to the nearest side of the rough quad, the
   corner regions are discarded, ``cv2.fitLine`` fits each side and the four
   line intersections give sub-pixel corners of the card's bounding rectangle.
3. Candidates are scored on area fraction, solidity (rounded rectangle vs.
   quad fit) and aspect ratio vs. the standard 63x88 mm card. The best wins.
4. The quad is warped to a canonical 630x880 portrait image. Optional
   normalisation applies gray-world white balance and CLAHE on L.

The 180 degree orientation of the card cannot be determined from geometry
alone; the warp keeps whichever portrait orientation is closest to upright.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .synthetic import CARD_W, CARD_H

CARD_ASPECT = 63 / 88  # width / height


@dataclass
class Detection:
    corners: np.ndarray | None          # 4x2 float32 TL, TR, BR, BL in image px
    confidence: float
    method: str
    notes: list[str] = field(default_factory=list)
    scores: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.corners is not None and self.confidence >= 0.5


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points TL, TR, BR, BL, then rotate so the long side is vertical."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                  # clockwise in image coords starting ~left
    # start from the point with smallest x+y (top-left-ish)
    start = int(np.argmin(pts.sum(axis=1)))
    pts = np.roll(pts, -start, axis=0)
    top = np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[3])
    side = np.linalg.norm(pts[3] - pts[0]) + np.linalg.norm(pts[2] - pts[1])
    if top > side:                              # landscape -> rotate to portrait
        pts = np.roll(pts, -1, axis=0) if pts[1, 1] < pts[3, 1] else np.roll(pts, 1, axis=0)
    return pts.astype(np.float32)


def background_distance(img: np.ndarray) -> np.ndarray:
    """Per-pixel normalised Lab distance from a background model.

    The background is modelled as a plane per Lab channel (a + b*x + c*y), fitted by least
    squares to the outer 3% frame of the photo. A plane absorbs the smooth lighting gradients
    of hand-held photos that a single median colour cannot."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    m = max(4, int(0.03 * min(h, w)))
    frame = np.zeros((h, w), bool)
    frame[:m], frame[-m:], frame[:, :m], frame[:, -m:] = True, True, True, True
    yy, xx = np.nonzero(frame)
    A = np.column_stack([np.ones_like(xx), xx / w, yy / h]).astype(np.float32)
    vals = lab[frame]
    coef, *_ = np.linalg.lstsq(A, vals, rcond=None)
    resid = vals - A @ coef
    spread = np.median(np.abs(resid), axis=0) + 1.0
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    model = coef[0] + gx[..., None] / w * coef[1] + gy[..., None] / h * coef[2]
    return np.sqrt((((lab - model) / spread) ** 2).sum(axis=2))


def _mask_background(img: np.ndarray) -> np.ndarray:
    dist = background_distance(img)
    dist = np.clip(dist / (np.percentile(dist, 99.5) + 1e-6) * 255, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=3)
    return _fill_holes(mask)


def outside_ring_background_frac(dist: np.ndarray, quad: np.ndarray) -> float:
    """Fraction of a thin ring just outside `quad` that looks like background.

    Low values mean something non-background surrounds the outline, i.e. the detector has
    probably locked onto an inner printed frame rather than the physical card edge."""
    c = quad.mean(axis=0)
    outer = c + (quad - c) * 1.10
    inner = c + (quad - c) * 1.03
    ring = np.zeros(dist.shape, np.uint8)
    cv2.fillConvexPoly(ring, outer.astype(np.int32), 1)
    cv2.fillConvexPoly(ring, inner.astype(np.int32), 0)
    v = dist[ring > 0]
    return float((v < 4.0).mean()) if v.size else 0.0


def _mask_edges(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    gray = cv2.bilateralFilter(gray, 9, 50, 50)
    v = np.median(gray)
    edges = cv2.Canny(gray, int(max(0, 0.66 * v)), int(min(255, 1.33 * v)))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, iterations=2)
    return _fill_holes(edges)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cnts, -1, 255, -1)
    return out


def _refine_quad(contour: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Fit a line to each side of the contour and intersect neighbours."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        ab = b - a
        L = np.linalg.norm(ab) + 1e-6
        n = np.array([-ab[1], ab[0]]) / L
        t = ((pts - a) @ ab) / (L * L)
        d = np.abs((pts - a) @ n)
        sel = (t > 0.15) & (t < 0.85) & (d < 0.04 * L + 3)
        if sel.sum() < 10:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(pts[sel], cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return quad
        s = np.linalg.solve(A, p2 - p1)
        out.append(p1 + s[0] * d1)
    return np.array(out, np.float32)


def _score(contour: np.ndarray, quad: np.ndarray, img_area: float) -> dict:
    q_area = cv2.contourArea(quad)
    c_area = cv2.contourArea(contour)
    o = order_corners(quad)
    w = (np.linalg.norm(o[1] - o[0]) + np.linalg.norm(o[2] - o[3])) / 2
    h = (np.linalg.norm(o[3] - o[0]) + np.linalg.norm(o[2] - o[1])) / 2
    aspect = w / max(h, 1e-6)
    area_frac = q_area / img_area
    solidity = c_area / max(q_area, 1e-6)
    aspect_score = float(np.exp(-((aspect - CARD_ASPECT) / 0.08) ** 2))
    area_score = float(np.clip((area_frac - 0.03) / 0.12, 0, 1) * (area_frac < 0.97))
    solid_score = float(np.clip(1 - abs(1 - solidity) / 0.08, 0, 1))
    conf = aspect_score * 0.4 + solid_score * 0.4 + area_score * 0.2
    if aspect_score < 0.05 or area_score == 0:
        conf *= 0.3
    return dict(aspect=round(float(aspect), 4), area_frac=round(float(area_frac), 4),
                solidity=round(float(solidity), 4), confidence=round(float(conf), 4))


def corner_rounding(contour: np.ndarray, quad: np.ndarray) -> float:
    """Median gap between each fitted (line-intersection) corner and the contour, / card width.

    Die-cut cards have rounded corners, so the contour stays ~0.4 r away from the intersection
    of the fitted sides (~0.015-0.02 of width for a standard 3 mm radius). A printed inner
    frame has sharp corners and a gap near 0. Square-cut vintage cards also read near 0, so this
    is used to lower confidence and ask for review, never to reject an outline."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    w = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
    gaps = [float(np.min(np.linalg.norm(pts - c, axis=1))) for c in quad]
    return float(np.median(gaps) / max(w, 1e-6))


SQUARE_CORNER_GAP = 0.006  # between sharp frames (<= 0.0021) and rounded cards (>= 0.0144) on synthetic data


def _candidates(mask: np.ndarray):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
        if cv2.contourArea(c) < 0.02 * mask.size:
            continue
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        quad = None
        for eps in (0.02, 0.03, 0.04, 0.06):
            ap = cv2.approxPolyDP(hull, eps * peri, True)
            if len(ap) == 4:
                quad = ap.reshape(4, 2).astype(np.float32)
                break
        if quad is None:
            quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
        yield c, order_corners(quad)


def detect_card(img: np.ndarray) -> Detection:
    """Locate the card in a photograph. Returns corners or a low-confidence result."""
    h, w = img.shape[:2]
    scale = 1000 / max(h, w) if max(h, w) > 1000 else 1.0
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else img
    cands = []
    bgd = background_distance(small)
    for method, fn in (("background", _mask_background), ("edges", _mask_edges)):
        mask = fn(small)
        for contour, quad in _candidates(mask):
            refined = order_corners(_refine_quad(contour, quad))
            sc = _score(contour, refined, small.shape[0] * small.shape[1])
            sc["outside_bg_frac"] = round(outside_ring_background_frac(bgd, refined), 3)
            if sc["outside_bg_frac"] < 0.6:
                sc["confidence"] = round(sc["confidence"] * 0.5, 4)
            sc["corner_rounding"] = round(corner_rounding(contour, refined), 4)
            if sc["corner_rounding"] < SQUARE_CORNER_GAP:
                sc["confidence"] = round(sc["confidence"] * 0.45, 4)
            cands.append(Detection(refined / scale, sc["confidence"], method, [], sc))
    best = Detection(None, 0.0, "none", ["No card-like quadrilateral found."])
    if cands:
        top = max(c.confidence for c in cands)
        # The inner artwork frame is also card-shaped; among plausible candidates prefer the
        # outermost (largest) one so we lock onto the physical card edge.
        plausible = [c for c in cands if c.confidence >= 0.8 * top]
        best = max(plausible, key=lambda c: c.scores["area_frac"])
        # A second, separate card-shaped object (neither contains the other's centre) means the
        # photo holds several cards or card-like things: we cannot know which one is meant.
        others = [c for c in cands if c.confidence >= 0.5 and not _nested(c.corners, best.corners)]
        best.scores["separate_candidates"] = len(others)
        if others:
            best.confidence = round(best.confidence * 0.6, 4)
            best.notes.append(f"{len(others)} other separate card-like object(s) found: confirm this is the card "
                              "you mean, or photograph one card at a time.")
    if best.corners is not None and best.confidence < 0.5:
        best.notes.append("Low detection confidence: verify the outline and correct corners manually.")
        if best.scores.get("corner_rounding", 1) < SQUARE_CORNER_GAP:
            best.notes.append("The outline has sharp corners. Die-cut cards normally have rounded corners, "
                              "so this may be a printed inner frame (or a square-cut vintage card).")
        if best.scores.get("outside_bg_frac", 1) < 0.6:
            best.notes.append("The area just outside the outline does not look like background: the outline "
                              "may be an inner printed frame (card border similar to the background?).")
    return best


def _nested(a: np.ndarray, b: np.ndarray) -> bool:
    """True if either quad contains the other's centre (same object, or inner frame and card)."""
    inside = lambda q, p: cv2.pointPolygonTest(q.astype(np.float32).reshape(-1, 1, 2), tuple(map(float, p)), False) >= 0
    return inside(a, b.mean(axis=0)) or inside(b, a.mean(axis=0))


def warp_card(img: np.ndarray, corners: np.ndarray, size=(CARD_W, CARD_H)) -> np.ndarray:
    W, H = size
    dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    M = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def normalise(card: np.ndarray, clahe: bool = True, white_balance: bool = False) -> np.ndarray:
    """Optional gray-world white balance, then CLAHE on the Lab L channel.

    White balance is off by default: on strongly coloured cards gray-world shifts true whites
    (the very thing whitening inspection looks for) towards the complementary colour."""
    out = card
    if white_balance:
        f = card.astype(np.float32)
        means = f.reshape(-1, 3).mean(axis=0)
        f *= means.mean() / np.maximum(means, 1e-6)
        out = np.clip(f, 0, 255).astype(np.uint8)
    if clahe:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(1.5, (8, 8)).apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return out


def draw_outline(img: np.ndarray, corners: np.ndarray, color=(0, 255, 170)) -> np.ndarray:
    out = img.copy()
    t = max(2, int(round(max(img.shape[:2]) / 400)))
    cv2.polylines(out, [np.asarray(corners).astype(np.int32)], True, color, t, cv2.LINE_AA)
    for i, (x, y) in enumerate(np.asarray(corners)):
        cv2.circle(out, (int(x), int(y)), t * 4, (0, 140, 255), -1, cv2.LINE_AA)
        cv2.putText(out, "TL TR BR BL".split()[i], (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    t * 0.4, (0, 140, 255), max(1, t // 2), cv2.LINE_AA)
    return out


def corner_error(pred: np.ndarray, truth: np.ndarray) -> float:
    """Mean corner distance (px), invariant to 180-degree rotation of the order."""
    pred, truth = np.asarray(pred), np.asarray(truth)
    errs = [np.linalg.norm(np.roll(pred, k, axis=0) - truth, axis=1).mean() for k in (0, 2)]
    return float(min(errs))
