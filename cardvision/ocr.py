"""Metadata extraction with EasyOCR (pretrained CRAFT detector + CRNN recogniser).

The OCR models are used as-is (pretrained by the EasyOCR project); nothing is
trained here. Parsing on top of the raw OCR output is rule-based:

* card number: ``NNN/NNN`` or ``#NNN`` patterns,
* year: a plausible 19xx/20xx token,
* name: the tallest text line in the top 20% of the card (where names are
  printed on most layouts), falling back to the tallest line overall.

Every field carries the OCR confidence of the token it came from, and the
proposed label is only a *draft* for the grader to edit.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np


@dataclass
class OcrToken:
    text: str
    confidence: float
    bbox: list[list[int]]    # 4 points in card px

    @property
    def height(self) -> float:
        ys = [p[1] for p in self.bbox]
        return max(ys) - min(ys)

    @property
    def cy(self) -> float:
        return float(np.mean([p[1] for p in self.bbox]))


@dataclass
class Metadata:
    tokens: list[OcrToken]
    name: tuple[str, float] | None = None
    number: tuple[str, float] | None = None
    year: tuple[str, float] | None = None
    orientation: int = 0
    notes: list[str] = field(default_factory=list)

    def label(self) -> str:
        parts = [self.name[0] if self.name else "Unknown card"]
        if self.number:
            parts.append(f"#{self.number[0]}")
        if self.year:
            parts.append(self.year[0])
        return " | ".join(parts)

    def to_dict(self) -> dict:
        f = lambda v: None if v is None else {"value": v[0], "confidence": round(float(v[1]), 3)}
        return {"name": f(self.name), "number": f(self.number), "year": f(self.year),
                "orientation_deg": self.orientation, "proposed_label": self.label(),
                "tokens": [{"text": t.text, "confidence": round(t.confidence, 3)} for t in self.tokens],
                "notes": self.notes}


@lru_cache(maxsize=1)
def get_reader():
    import easyocr  # heavy import, deferred
    return easyocr.Reader(["en"], gpu=False, verbose=False)


NUM_RE = re.compile(r"(\d{1,4})\s*[/\\|]\s*(\d{1,4})")
HASH_RE = re.compile(r"#\s*(\d{1,4})")
YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")


def parse_tokens(tokens: list[OcrToken], card_h: int) -> Metadata:
    md = Metadata(tokens)
    for t in tokens:
        m = NUM_RE.search(t.text)
        if m and (md.number is None or t.confidence > md.number[1]):
            md.number = (f"{m.group(1)}/{m.group(2)}", t.confidence)
        elif md.number is None and (m := HASH_RE.search(t.text)):
            md.number = (m.group(1), t.confidence)
        y = YEAR_RE.search(t.text)
        if y and (md.year is None or t.confidence > md.year[1]):
            md.year = (y.group(1), t.confidence)
    words = [t for t in tokens if re.search(r"[A-Za-z]{3,}", t.text) and not NUM_RE.search(t.text)]
    top = [t for t in words if t.cy < 0.2 * card_h]
    pool = top or words
    if pool:
        best = max(pool, key=lambda t: t.height * (0.5 + t.confidence))
        # merge tokens on the same line as the chosen one (EasyOCR may split words)
        line = sorted([t for t in pool if abs(t.cy - best.cy) < 0.5 * best.height],
                      key=lambda t: min(p[0] for p in t.bbox))
        md.name = (" ".join(t.text for t in line), float(np.mean([t.confidence for t in line])))
    if md.name is None:
        md.notes.append("No name-like text found.")
    if md.number is None:
        md.notes.append("No card number pattern (NNN/NNN or #NNN) found.")
    return md


def run_ocr(card_bgr: np.ndarray, try_flip: bool = True) -> Metadata:
    """OCR the card; if few confident tokens are found, retry rotated 180 degrees."""
    reader = get_reader()

    def once(img):
        res = reader.readtext(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        return [OcrToken(str(t), float(c), [[int(x), int(y)] for x, y in b]) for b, t, c in res]

    toks = once(card_bgr)
    orient = 0
    if try_flip:
        score = sum(t.confidence for t in toks if t.confidence > 0.5)
        flipped = once(cv2.rotate(card_bgr, cv2.ROTATE_180))
        if sum(t.confidence for t in flipped if t.confidence > 0.5) > score * 1.2:
            toks, orient = flipped, 180
    md = parse_tokens(toks, card_bgr.shape[0])
    md.orientation = orient
    if orient:
        md.notes.append("Text read better with the card rotated 180 degrees; image was likely upside down.")
    return md
