"""Tests that need pretrained model weights (EasyOCR, CLIP). Skipped unless RUN_MODEL_TESTS=1."""
import os
from pathlib import Path

import cv2
import pytest

from cardvision.detection import detect_card, warp_card
from cardvision.ocr import OcrToken, parse_tokens
from cardvision.synthetic import make_sample

ROOT = Path(__file__).resolve().parents[1]
models = pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1")


def tok(text, y, h=30, conf=0.9):
    return OcrToken(text, conf, [[10, y], [200, y], [200, y + h], [10, y + h]])


def test_parse_tokens_rules():
    md = parse_tokens([tok("Volt Lynx", 40, 40), tok("Some rules text", 500, 15), tok("012/200", 820, 18),
                       tok("(c) 1999", 850, 12)], 880)
    assert md.name[0] == "Volt Lynx"
    assert md.number[0] == "012/200"
    assert md.year[0] == "1999"
    assert md.label() == "Volt Lynx | #012/200 | 1999"


def test_parse_tokens_reports_missing():
    md = parse_tokens([], 880)
    assert md.name is None and md.number is None and len(md.notes) == 2


@models
def test_ocr_reads_synthetic_name_and_number():
    from cardvision.ocr import run_ocr
    p = make_sample(500)
    card = warp_card(p.image, detect_card(p.image).corners)
    md = run_ocr(card)
    assert md.name and md.name[0].lower() == p.card.name.lower()
    assert md.number and md.number[0] == p.card.number


@models
def test_similarity_top1_on_bundled_samples():
    import json
    from cardvision.similarity import ReferenceIndex
    idx = ReferenceIndex(ROOT / "data" / "reference").build()
    for f in sorted((ROOT / "data" / "samples").glob("*_front.jpg")):
        img = cv2.imread(str(f))
        card = warp_card(img, detect_card(img).corners)
        truth = json.loads(Path(str(f).replace("_front.jpg", "_truth.json")).read_text())["reference"]
        assert idx.search(card, 1)[0].name == truth
