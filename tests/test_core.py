"""Fast, deterministic tests for the classical CV pipeline (no model downloads)."""
import json

import numpy as np
import pytest

from cardvision.centering import analyse_centring, manual_centring, ratio
from cardvision.defects import detect_defects
from cardvision.detection import corner_error, detect_card, order_corners, warp_card
from cardvision.report import build_report, to_json, to_pdf
from cardvision.review import ReviewStore
from cardvision.synthetic import CARD_H, CARD_W, make_card, make_sample


def _flip(b):
    x, y, w, h = b
    return (CARD_W - x - w, CARD_H - y - h, w, h)


def _overlap(a, b, pad=6):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax - pad < bx + bw and bx - pad < ax + aw and ay - pad < by + bh and by - pad < ay + ah


def test_order_corners_handles_shuffled_and_landscape():
    pts = np.float32([[100, 0], [0, 0], [0, 140], [100, 140]])
    o = order_corners(pts)
    assert np.allclose(o[0], [0, 0]) and np.allclose(o[2], [100, 140])
    land = np.float32([[0, 0], [140, 0], [140, 100], [0, 100]])
    o = order_corners(land)
    w = np.linalg.norm(o[1] - o[0])
    h = np.linalg.norm(o[3] - o[0])
    assert h > w  # rotated to portrait


@pytest.mark.parametrize("seed", [0, 2, 4, 6, 8])
def test_detection_corner_error_under_3px(seed):
    # wood background: contrasts with every non-white palette (black-on-dark is a documented failure)
    p = make_sample(seed, background="wood", rotation_deg=12.0, perspective=0.03)
    d = detect_card(p.image)
    assert d.ok
    assert corner_error(d.corners, order_corners(p.corners)) < 3.0


def test_known_failure_black_border_on_dark_background():
    """Documents a real limitation: border ~ background, detector locks onto the inner frame."""
    p = make_sample(6, background="dark", rotation_deg=12.0, perspective=0.03, palette_index=2)
    d = detect_card(p.image)
    assert corner_error(d.corners, order_corners(p.corners)) > 20
    assert not d.ok, "the wrong outline must at least be flagged (sharp-corner cue)"


def test_two_separate_cards_lower_confidence():
    """Two cards side by side: whichever is picked, the reviewer is told there is another."""
    a, b = make_sample(3, background="wood", rotation_deg=0.0, perspective=0.0), make_sample(4, background="wood", rotation_deg=0.0, perspective=0.0)
    img = np.hstack([a.image, b.image])
    d = detect_card(img)
    assert d.scores.get("separate_candidates", 0) >= 1
    assert any("other separate card-like" in n for n in d.notes)


def test_detection_reports_none_on_blank_image():
    d = detect_card(np.full((600, 500, 3), 128, np.uint8))
    assert not d.ok


@pytest.mark.parametrize("seed", [10, 11, 12])
def test_centring_widths_within_4px(seed):
    p = make_sample(seed, background="wood")
    d = detect_card(p.image)
    c = analyse_centring(warp_card(p.image, d.corners))
    assert c.reliable
    t = p.card.borders
    errs = min(
        max(abs(c.sides[k].width_px - t[k]) for k in t),
        max(abs(c.sides[k].width_px - t[o]) for k, o in
            [("left", "right"), ("right", "left"), ("top", "bottom"), ("bottom", "top")]),
    )
    assert errs <= 4


def test_centring_on_canonical_card_is_exact_within_2px():
    rng = np.random.default_rng(1)
    b = {"left": 20, "right": 50, "top": 35, "bottom": 35}
    card = make_card(rng, borders=b)
    c = analyse_centring(card.card)
    for k, v in b.items():
        assert abs(c.sides[k].width_px - v) <= 2
    assert c.lr[0] < 35  # clearly off-centre left/right


@pytest.mark.parametrize("seed", [100, 101, 102, 103])
def test_full_art_card_is_flagged_not_measured(seed):
    p = make_sample(seed, full_art=True, background="dark")
    d = detect_card(p.image)
    c = analyse_centring(warp_card(p.image, d.corners))
    assert not c.reliable
    assert c.notes


def test_manual_centring_and_ratio():
    assert ratio(30, 30) == (50.0, 50.0)
    m = manual_centring({"left": 20, "right": 30, "top": 25, "bottom": 25})
    assert m.manual and m.reliable and m.lr == (40.0, 60.0)


@pytest.mark.parametrize("kind,seed", [("corner_wear", 303), ("edge_whitening", 304), ("surface_scratch", 308)])
def test_defect_candidate_found(kind, seed):
    p = make_sample(seed, defects=[kind], background="wood")
    d = detect_card(p.image)
    r = detect_defects(warp_card(p.image, d.corners))
    gt = p.card.defects[0].bbox
    assert any(c.kind == kind and (_overlap(c.bbox, gt) or _overlap(c.bbox, _flip(gt))) for c in r.candidates)


@pytest.mark.parametrize("seed", [400, 401, 402])
def test_clean_card_has_no_candidates(seed):
    p = make_sample(seed)
    d = detect_card(p.image)
    assert detect_defects(warp_card(p.image, d.corners)).candidates == []


def test_white_border_limitation_is_reported():
    rng = np.random.default_rng(3)
    card = make_card(rng, palette_index=5)
    r = detect_defects(card.card)
    assert any("white" in lim.lower() for lim in r.limitations)


def test_review_store_roundtrip_and_validation(tmp_path):
    store = ReviewStore(tmp_path / "r.sqlite")
    human = {"findings": [{"id": "D01", "status": "accepted"}]}
    rid = store.save({"sides": {}}, human, "A. Grader", "Test card", "ok", "8.5", "0.1.0")
    rec = store.get(rid)
    assert rec["final_grade"] == "8.5" and rec["human"] == human and rec["automated"] == {"sides": {}}
    assert store.list()[0]["id"] == rid
    with pytest.raises(ValueError):
        store.save({}, {"findings": [{"status": "maybe"}]}, "x", "y", "", None, "0.1.0")


def test_report_json_and_pdf():
    human = {"findings": [{"id": "D01", "side": "front", "kind": "corner_wear", "location": "top_left",
                           "bbox": [1, 2, 3, 4], "score": 0.5, "status": "rejected", "correction": ""}]}
    rep = build_report({"sides": {}}, human, "A. Grader", "note \u2014 dash", None, "Card \u00e9")
    parsed = json.loads(to_json(rep))
    assert parsed["human_review"]["final_grade"] is None
    assert "not a grade" in parsed["disclaimer"]
    pdf = to_pdf(rep, {"img": np.zeros((880, 630, 3), np.uint8)})
    assert pdf[:4] == b"%PDF"
