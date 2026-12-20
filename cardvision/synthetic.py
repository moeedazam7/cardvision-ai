"""Synthetic trading-card generator with exact ground truth.

Cards are rendered in a canonical "card space" (CARD_W x CARD_H pixels, the
2.5in x 3.5in ratio at ~252 dpi) and then projected into a simulated photograph
with rotation, perspective, lighting gradients, noise and blur. Because every
step is a known transform, the generator returns exact ground truth for:

* the four card corners in photo coordinates,
* the border width on each side in card-space pixels,
* the bounding box (card space) of every simulated defect.

This is what lets centring and perspective correction be *measured* rather
than eyeballed. The designs are deliberately generic and do not imitate any
real card brand.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

CARD_W, CARD_H = 630, 880
CORNER_RADIUS = 30  # ~5% of width, close to the 1/8in radius on standard cards

PALETTES = [
    # (border BGR, frame BGR, art base BGR)
    ((40, 200, 240), (60, 60, 160), (180, 120, 60)),     # yellow border
    ((170, 90, 30), (230, 230, 230), (60, 140, 60)),     # blue border
    ((30, 30, 30), (90, 160, 210), (150, 60, 120)),      # black border
    ((60, 60, 190), (240, 220, 180), (40, 110, 170)),    # red border
    ((90, 150, 60), (40, 40, 90), (200, 170, 90)),       # green border
    ((235, 235, 235), (120, 50, 30), (60, 90, 200)),     # white border (hard case)
]

NAMES = ["Ember Drake", "Tidal Golem", "Volt Lynx", "Moss Titan", "Frost Wisp",
         "Iron Beetle", "Solar Hawk", "Shade Viper", "Quartz Owl", "Storm Ram"]


@dataclass
class Defect:
    kind: str                 # corner_wear | edge_whitening | surface_scratch
    bbox: tuple[int, int, int, int]  # x, y, w, h in card space
    location: str = ""


@dataclass
class SyntheticCard:
    card: np.ndarray                      # canonical card image (BGR), CARD_H x CARD_W
    borders: dict[str, int]               # left/right/top/bottom border width (px)
    name: str
    number: str
    defects: list[Defect] = field(default_factory=list)
    palette_index: int = 0

    def truth(self) -> dict:
        return {"borders": self.borders, "name": self.name, "number": self.number,
                "defects": [asdict(d) for d in self.defects], "palette_index": self.palette_index}


@dataclass
class SyntheticPhoto:
    image: np.ndarray            # simulated photograph (BGR)
    corners: np.ndarray          # 4x2 float32, TL TR BR BL of the card rectangle in photo px
    card: SyntheticCard
    params: dict


def rounded_mask(w: int = CARD_W, h: int = CARD_H, r: int = CORNER_RADIUS) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w - 1, h - 1 - r), 255, -1)
    for cx, cy in [(r, r), (w - 1 - r, r), (w - 1 - r, h - 1 - r), (r, h - 1 - r)]:
        cv2.circle(m, (cx, cy), r, 255, -1)
    return m


def make_card(rng: np.random.Generator, borders: dict[str, int] | None = None,
              palette_index: int | None = None, name: str | None = None,
              number: str | None = None, defects: list[str] | None = None,
              full_art: bool = False) -> SyntheticCard:
    """Render one canonical card. `defects` is a list of kinds to inject.

    ``full_art=True`` renders artwork edge-to-edge with no printed border, the case where
    centring cannot be measured from an artwork frame and must be flagged."""
    if palette_index is None:
        palette_index = int(rng.integers(0, len(PALETTES) - 1))  # exclude white by default
    border_c, frame_c, art_c = PALETTES[palette_index]
    if borders is None:
        borders = {k: int(rng.integers(22, 60)) for k in ("left", "right", "top", "bottom")}
    name = name or str(rng.choice(NAMES))
    number = number or f"{int(rng.integers(1, 199)):03d}/200"

    img = np.zeros((CARD_H, CARD_W, 3), np.uint8)
    img[:] = border_c
    # subtle printed texture on the border so it is not perfectly flat
    img = np.clip(img.astype(np.int16) + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)

    l, r, t, b = borders["left"], borders["right"], borders["top"], borders["bottom"]
    x0, y0, x1, y1 = l, t, CARD_W - r, CARD_H - b
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), frame_c, -1)

    fw, fh = x1 - x0, y1 - y0
    # name bar
    pad = 10
    cv2.rectangle(img, (x0 + pad, y0 + pad), (x1 - pad, y0 + pad + 46), (245, 245, 245), -1)
    cv2.putText(img, name, (x0 + pad + 10, y0 + pad + 34), cv2.FONT_HERSHEY_DUPLEX, 1.05,
                (20, 20, 20), 2, cv2.LINE_AA)
    # artwork window: gradient + random shapes
    ax0, ay0, ax1, ay1 = x0 + pad, y0 + pad + 56, x1 - pad, y0 + int(fh * 0.62)
    gy = np.linspace(0.6, 1.2, ay1 - ay0)[:, None, None]
    art = np.clip(np.array(art_c, np.float32)[None, None, :] * gy, 0, 255)
    art = np.repeat(art, ax1 - ax0, axis=1).astype(np.uint8)
    for _ in range(6):
        c = tuple(int(v) for v in rng.integers(30, 230, 3))
        cx, cy = int(rng.integers(0, ax1 - ax0)), int(rng.integers(0, ay1 - ay0))
        cv2.circle(art, (cx, cy), int(rng.integers(15, 70)), c, -1, cv2.LINE_AA)
    img[ay0:ay1, ax0:ax1] = art
    # text box with "rules" lines
    ty0 = ay1 + 12
    cv2.rectangle(img, (x0 + pad, ty0), (x1 - pad, y1 - 50), (225, 235, 240), -1)
    for i in range(3):
        yy = ty0 + 30 + i * 30
        if yy < y1 - 60:
            cv2.line(img, (x0 + 25, yy), (x1 - 25 - int(rng.integers(0, 120)), yy), (120, 120, 120), 3)
    num_c = (20, 20, 20) if np.mean(frame_c) > 140 else (240, 240, 240)  # legible on the frame
    cv2.putText(img, number, (x1 - 150, y1 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.75, num_c, 2,
                cv2.LINE_AA)

    if full_art:
        img = _full_art(img, rng, name, number)
        borders = {k: 0 for k in borders}
    card = SyntheticCard(img, dict(borders), name, number, [], palette_index)
    for kind in defects or []:
        _inject(card, kind, rng)
    return card


def _full_art(img: np.ndarray, rng: np.random.Generator, name: str, number: str) -> np.ndarray:
    yy, xx = np.mgrid[0:CARD_H, 0:CARD_W].astype(np.float32)
    c0, c1 = rng.integers(30, 230, 3), rng.integers(30, 230, 3)
    t = ((xx / CARD_W + yy / CARD_H) / 2)[..., None]
    art = (c0 * (1 - t) + c1 * t).astype(np.float32)
    art += 18 * np.sin(xx / 23 + rng.uniform(0, 6))[..., None] * np.cos(yy / 31)[..., None]
    out = np.clip(art, 0, 255).astype(np.uint8)
    for _ in range(14):
        c = tuple(int(v) for v in rng.integers(20, 235, 3))
        cv2.circle(out, (int(rng.integers(0, CARD_W)), int(rng.integers(0, CARD_H))),
                   int(rng.integers(20, 120)), c, -1, cv2.LINE_AA)
    cv2.putText(out, name, (40, 70), cv2.FONT_HERSHEY_DUPLEX, 1.1, (250, 250, 250), 2, cv2.LINE_AA)
    cv2.putText(out, number, (CARD_W - 170, CARD_H - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (250, 250, 250), 2, cv2.LINE_AA)
    return out


def _inject(card: SyntheticCard, kind: str, rng: np.random.Generator) -> None:
    img = card.card
    whitish = (int(rng.integers(225, 250)),) * 3
    if kind == "corner_wear":
        corner = str(rng.choice(["top_left", "top_right", "bottom_right", "bottom_left"]))
        rad = int(rng.integers(14, 26))
        cx = CORNER_RADIUS // 2 if "left" in corner else CARD_W - 1 - CORNER_RADIUS // 2
        cy = CORNER_RADIUS // 2 if "top" in corner else CARD_H - 1 - CORNER_RADIUS // 2
        blob = np.zeros(img.shape[:2], np.uint8)
        pts = []
        for a in np.linspace(0, 2 * np.pi, 14, endpoint=False):
            rr = rad * rng.uniform(0.6, 1.2)
            pts.append((cx + rr * np.cos(a), cy + rr * np.sin(a)))
        cv2.fillPoly(blob, [np.array(pts, np.int32)], 255)
        blob &= rounded_mask()
        img[blob > 0] = whitish
        x, y, w, h = cv2.boundingRect(blob)
        card.defects.append(Defect(kind, (x, y, w, h), corner))
    elif kind == "edge_whitening":
        side = str(rng.choice(["left", "right", "top", "bottom"]))
        length = int(rng.integers(60, 160))
        horizontal = side in ("top", "bottom")
        span = CARD_W if horizontal else CARD_H
        start = int(rng.integers(CORNER_RADIUS + 20, span - CORNER_RADIUS - 20 - length))
        mask = np.zeros(img.shape[:2], np.uint8)
        for s in range(start, start + length, 3):
            depth = int(rng.integers(2, 7))
            if rng.random() < 0.8:
                if horizontal:
                    y = 0 if side == "top" else CARD_H - depth
                    cv2.rectangle(mask, (s, y), (s + 2, y + depth), 255, -1)
                else:
                    x = 0 if side == "left" else CARD_W - depth
                    cv2.rectangle(mask, (x, s), (x + depth, s + 2), 255, -1)
        mask &= rounded_mask()
        img[mask > 0] = whitish
        card.defects.append(Defect(kind, cv2.boundingRect(mask), side))
    elif kind == "surface_scratch":
        b = card.borders
        x0, y0 = b["left"] + 30, b["top"] + 80
        x1, y1 = CARD_W - b["right"] - 30, CARD_H - b["bottom"] - 80
        p0 = np.array([rng.integers(x0, x1), rng.integers(y0, y1)])
        ang = rng.uniform(0, np.pi)
        ln = rng.uniform(90, 220)
        p1 = np.clip(p0 + ln * np.array([np.cos(ang), np.sin(ang)]), [x0, y0], [x1, y1]).astype(int)
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.line(mask, tuple(int(v) for v in p0), tuple(int(v) for v in p1), 255, 2, cv2.LINE_AA)
        img[mask > 60] = (np.array(img[mask > 60], np.float32) * 0.3 + 0.7 * 240).astype(np.uint8)
        card.defects.append(Defect(kind, cv2.boundingRect((mask > 60).astype(np.uint8)), "surface"))
    else:
        raise ValueError(f"unknown defect kind {kind}")


def make_photo(card: SyntheticCard, rng: np.random.Generator, size=(1200, 1500),
               rotation_deg: float | None = None, perspective: float | None = None,
               lighting: float | None = None, noise: float | None = None,
               background: str | None = None) -> SyntheticPhoto:
    """Project the card into a simulated photograph with known corner positions."""
    W, H = size
    rotation_deg = float(rng.uniform(-25, 25)) if rotation_deg is None else rotation_deg
    perspective = float(rng.uniform(0, 0.06)) if perspective is None else perspective
    lighting = float(rng.uniform(0.0, 0.35)) if lighting is None else lighting
    noise = float(rng.uniform(2, 8)) if noise is None else noise
    background = background or str(rng.choice(["dark", "wood", "grey", "cloth"]))

    bg = _background(background, W, H, rng)

    scale = rng.uniform(0.95, 1.15) * min(W / CARD_W, H / CARD_H) * 0.62
    cw, ch = CARD_W * scale, CARD_H * scale
    src = np.float32([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]])
    base = np.float32([[-cw / 2, -ch / 2], [cw / 2, -ch / 2], [cw / 2, ch / 2], [-cw / 2, ch / 2]])
    th = np.deg2rad(rotation_deg)
    R = np.float32([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    dst = base @ R.T
    dst += rng.uniform(-perspective, perspective, dst.shape).astype(np.float32) * np.float32([cw, ch])
    center = np.float32([W / 2, H / 2]) + rng.uniform(-0.05, 0.05, 2).astype(np.float32) * np.float32([W, H])
    dst += center
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))

    warped = cv2.warpPerspective(card.card, M, (W, H), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpPerspective(rounded_mask(), M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
    # soft drop shadow
    shadow = cv2.GaussianBlur(alpha, (0, 0), 6)
    shadow = np.roll(shadow, (6, 6), axis=(0, 1))
    out = bg.astype(np.float32) * (1 - 0.35 * shadow[..., None])
    out = out * (1 - alpha[..., None]) + warped.astype(np.float32) * alpha[..., None]

    # lighting gradient (directional) + vignetting
    gx = rng.uniform(-1, 1)
    gy = rng.uniform(-1, 1)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    grad = 1 + lighting * (gx * (xx / W - 0.5) + gy * (yy / H - 0.5)) * 2
    out *= grad[..., None]
    out += rng.normal(0, noise, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (3, 3), 0.6)

    params = dict(rotation_deg=rotation_deg, perspective=perspective, lighting=lighting, noise=noise,
                  background=background)
    return SyntheticPhoto(out, dst.astype(np.float32), card, params)


def _background(kind: str, W: int, H: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "dark":
        bg = np.full((H, W, 3), rng.integers(20, 45), np.float32)
    elif kind == "grey":
        bg = np.full((H, W, 3), rng.integers(110, 150), np.float32)
    elif kind == "wood":
        xx = np.arange(W, dtype=np.float32)[None, :]
        yy = np.arange(H, dtype=np.float32)[:, None]
        stripes = 0.5 + 0.5 * np.sin(xx / 9 + 3 * np.sin(yy / 80))
        base = np.array([40, 80, 130], np.float32)
        bg = base[None, None, :] * (0.75 + 0.35 * stripes[..., None])
    else:  # cloth: textured mid-tone blue
        tex = rng.normal(0, 1, (H // 4, W // 4)).astype(np.float32)
        tex = cv2.resize(cv2.GaussianBlur(tex, (0, 0), 1.2), (W, H))
        bg = np.array([110, 70, 40], np.float32)[None, None, :] * (1 + 0.12 * tex[..., None])
    return np.clip(bg, 0, 255)


def make_sample(seed: int, defects: list[str] | None = None, full_art: bool = False,
                palette_index: int | None = None, **photo_kw) -> SyntheticPhoto:
    rng = np.random.default_rng(seed)
    card = make_card(rng, defects=defects, full_art=full_art, palette_index=palette_index)
    return make_photo(card, rng, **photo_kw)
