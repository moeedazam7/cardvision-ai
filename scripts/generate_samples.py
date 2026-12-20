"""Generate the bundled sample data.

data/reference/  canonical synthetic card designs (similarity-search gallery)
data/samples/    simulated photographs (front + back) with ground truth JSON

Run:  python scripts/generate_samples.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cardvision.synthetic import (CARD_W, CARD_H, NAMES, SyntheticCard, _inject, make_card,  # noqa: E402
                                  make_photo, rounded_mask)

N_REFERENCE = 24
# reference design 020 is printed deliberately off-centre (known ground truth for the demo)
OFF_CENTRE = {19: {"left": 22, "right": 58, "top": 30, "bottom": 46}}


def make_back(rng: np.random.Generator) -> np.ndarray:
    """Generic card back: concentric pattern, identical design for every card."""
    img = np.zeros((CARD_H, CARD_W, 3), np.uint8)
    img[:] = (120, 50, 30)
    for r in range(380, 0, -28):
        c = (160, 90, 40) if (r // 28) % 2 else (100, 40, 20)
        cv2.ellipse(img, (CARD_W // 2, CARD_H // 2), (int(r * 0.8), r), 0, 0, 360, c, -1, cv2.LINE_AA)
    cv2.putText(img, "CARDVISION", (150, CARD_H // 2 + 15), cv2.FONT_HERSHEY_DUPLEX, 1.4,
                (230, 230, 230), 3, cv2.LINE_AA)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    return img


def main() -> None:
    ref = ROOT / "data" / "reference"
    smp = ROOT / "data" / "samples"
    ref.mkdir(parents=True, exist_ok=True)
    smp.mkdir(parents=True, exist_ok=True)

    designs = {}
    for i in range(N_REFERENCE):
        rng = np.random.default_rng(1000 + i)
        name = NAMES[i % len(NAMES)]
        card = make_card(rng, borders=OFF_CENTRE.get(i), name=name, number=f"{i + 1:03d}/200",
                         palette_index=i % 5)
        img = card.card.copy()
        img[rounded_mask() == 0] = 255
        fname = f"{i + 1:03d}_{name.replace(' ', '_')}"
        cv2.imwrite(str(ref / f"{fname}.png"), img)
        designs[fname] = 1000 + i

    # Photographed samples: re-render a reference design (same seed => same artwork) then add
    # defects / photo conditions, so the similarity search has a true match.
    scenarios = [
        ("sample_01_clean", 0, [], dict(background="wood")),
        ("sample_02_corner_wear", 3, ["corner_wear"], dict(background="dark")),
        ("sample_03_edge_whitening", 7, ["edge_whitening"], dict(background="grey")),
        ("sample_04_scratch", 10, ["surface_scratch"], dict(background="cloth", lighting=0.3)),
        ("sample_05_multi_defect", 14, ["corner_wear", "edge_whitening", "surface_scratch"],
         dict(background="wood", rotation_deg=18.0, perspective=0.05)),
        ("sample_06_off_centre", 19, [], dict(background="dark")),
    ]
    back_rng = np.random.default_rng(7)
    back = make_back(back_rng)
    for fname, ref_i, defects, kw in scenarios:
        seed = 1000 + ref_i
        rng = np.random.default_rng(seed)
        name = NAMES[ref_i % len(NAMES)]
        card = make_card(rng, borders=OFF_CENTRE.get(ref_i), name=name, number=f"{ref_i + 1:03d}/200",
                         palette_index=ref_i % 5)
        prng = np.random.default_rng(seed + 50)
        for d in defects:
            _inject(card, d, prng)
        photo = make_photo(card, prng, **kw)
        cv2.imwrite(str(smp / f"{fname}_front.jpg"), photo.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        back_card = SyntheticCard(back.copy(), {k: 0 for k in card.borders}, "", "")
        bphoto = make_photo(back_card, prng, background=kw.get("background"))
        cv2.imwrite(str(smp / f"{fname}_back.jpg"), bphoto.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        truth = card.truth() | {"corners": photo.corners.round(2).tolist(), "photo": photo.params,
                                "reference": f"{ref_i + 1:03d}_{name.replace(' ', '_')}"}
        (smp / f"{fname}_truth.json").write_text(json.dumps(truth, indent=2))
    print(f"wrote {N_REFERENCE} reference designs and {len(scenarios)} sample photo pairs")


if __name__ == "__main__":
    main()
