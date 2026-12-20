"""Reproducible evaluation on synthetic cards with exact ground truth.

    python scripts/evaluate.py            # classical CV only (~1 min)
    python scripts/evaluate.py --models   # + OCR and CLIP (downloads weights, several minutes on CPU)

Writes docs/evaluation_results.json and docs/EVALUATION.md. All numbers are
produced by this script from fixed seeds; nothing is hand-entered.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cardvision.centering import analyse_centring  # noqa: E402
from cardvision.defects import detect_defects  # noqa: E402
from cardvision.detection import corner_error, detect_card, order_corners, warp_card  # noqa: E402
from cardvision.synthetic import CARD_H, CARD_W, NAMES, PALETTES, make_card, make_photo, make_sample  # noqa: E402

DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)
MM_PER_PX = 63.0 / CARD_W
OK_PX = 5.0  # a detection counts as correct if mean corner error < 5 px


def contrast(photo) -> float:
    """Delta E between the card's border colour and the median background colour."""
    lab = cv2.cvtColor(photo.image, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    m = np.zeros(photo.image.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, photo.corners.astype(np.int32), 1)
    bg = np.median(lab[m.reshape(-1) == 0], axis=0)
    border = cv2.cvtColor(np.uint8([[PALETTES[photo.card.palette_index][0]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    return float(np.linalg.norm(bg - border))


def match_widths(meas: dict, truth: dict) -> dict:
    """Align for a possible 180-degree warp, return signed errors per side."""
    flip = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
    e0 = {k: meas[k] - truth[k] for k in truth}
    e1 = {k: meas[k] - truth[flip[k]] for k in truth}
    return e0 if sum(map(abs, e0.values())) <= sum(map(abs, e1.values())) else e1


def eval_geometry(n: int) -> dict:
    rows = []
    for s in range(n):
        p = make_sample(10_000 + s)
        t0 = time.perf_counter()
        d = detect_card(p.image)
        ms = 1000 * (time.perf_counter() - t0)
        err = corner_error(d.corners, order_corners(p.corners)) if d.corners is not None else float("inf")
        row = dict(seed=10_000 + s, corner_err=err, conf=d.confidence, contrast=contrast(p), ms=ms, **p.params)
        if err < OK_PX:
            c = analyse_centring(warp_card(p.image, d.corners))
            row["centring_reliable"] = c.reliable
            if all(c.sides[k].width_px is not None for k in p.card.borders):
                e = match_widths({k: c.sides[k].width_px for k in p.card.borders}, p.card.borders)
                row["width_err"] = e
                tb = p.card.borders
                true_lr = 100 * tb["left"] / (tb["left"] + tb["right"])
                true_tb = 100 * tb["top"] / (tb["top"] + tb["bottom"])
                # ratio error, taking the 180 flip into account via the aligned widths
                mw = {k: tb[k] + e[k] for k in tb}
                row["lr_err_pts"] = 100 * mw["left"] / (mw["left"] + mw["right"]) - true_lr
                row["tb_err_pts"] = 100 * mw["top"] / (mw["top"] + mw["bottom"]) - true_tb
        rows.append(row)

    ok = [r for r in rows if r["corner_err"] < OK_PX]
    errs = np.array([r["corner_err"] for r in ok])
    hi = [r for r in rows if r["contrast"] >= 25]
    lo = [r for r in rows if r["contrast"] < 25]
    failed = [r for r in rows if r["corner_err"] >= OK_PX]
    flagged_fail = [r for r in failed if r["conf"] < 0.5]
    w = np.array([[v for v in r["width_err"].values()] for r in ok if r.get("width_err")])
    rel = [r for r in ok if r.get("centring_reliable")]
    lr = np.array([abs(r["lr_err_pts"]) for r in rel if "lr_err_pts" in r])
    tbp = np.array([abs(r["tb_err_pts"]) for r in rel if "tb_err_pts" in r])
    return {
        "n": n,
        "detection": {
            "success_rate": len(ok) / n,
            "success_rate_contrast_ge_25": sum(r["corner_err"] < OK_PX for r in hi) / max(len(hi), 1),
            "n_contrast_ge_25": len(hi),
            "success_rate_contrast_lt_25": sum(r["corner_err"] < OK_PX for r in lo) / max(len(lo), 1),
            "n_contrast_lt_25": len(lo),
            "corner_err_px_median": float(np.median(errs)),
            "corner_err_px_p95": float(np.percentile(errs, 95)),
            "corner_err_px_max": float(errs.max()),
            "failures": len(failed),
            "failures_flagged_low_confidence": len(flagged_fail),
            "successes_flagged_low_confidence": sum(r["conf"] < 0.5 for r in ok),
            "median_ms": float(np.median([r["ms"] for r in rows])),
            "failure_examples": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()
                                  if k in ("seed", "corner_err", "conf", "contrast", "background")}
                                 for r in failed[:8]],
        },
        "centring": {
            "n_measured": int(len(w)),
            "reliable_rate": len(rel) / max(len(ok), 1),
            "width_mae_px": float(np.abs(w).mean()),
            "width_mae_mm": float(np.abs(w).mean() * MM_PER_PX),
            "width_bias_px": float(w.mean()),
            "width_p95_abs_px": float(np.percentile(np.abs(w), 95)),
            "width_max_abs_px": float(np.abs(w).max()),
            "lr_ratio_mae_pts": float(lr.mean()),
            "tb_ratio_mae_pts": float(tbp.mean()),
            "lr_ratio_p95_pts": float(np.percentile(lr, 95)),
        },
    }


def eval_full_art(n: int) -> dict:
    flagged = 0
    for s in range(n):
        p = make_sample(20_000 + s, full_art=True)
        d = detect_card(p.image)
        if d.corners is None:
            flagged += 1
            continue
        flagged += not analyse_centring(warp_card(p.image, d.corners)).reliable
    return {"n": n, "flagged_unreliable_rate": flagged / n}


def _overlap(a, b, pad=6):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax - pad < bx + bw and bx - pad < ax + aw and ay - pad < by + bh and by - pad < ay + ah


def _flip(b):
    x, y, w, h = b
    return (CARD_W - x - w, CARD_H - y - h, w, h)


def eval_defects(n_per_kind: int) -> dict:
    out = {}
    for ki, kind in enumerate(["corner_wear", "edge_whitening", "surface_scratch"]):
        tp = fn = fp = skipped = 0
        for s in range(n_per_kind):
            p = make_sample(30_000 + 1000 * ki + s, defects=[kind])
            d = detect_card(p.image)
            if d.corners is None or corner_error(d.corners, order_corners(p.corners)) >= OK_PX:
                skipped += 1  # detection failure; scored under detection
                continue
            r = detect_defects(warp_card(p.image, d.corners))
            gt = p.card.defects[0].bbox
            near = lambda c: _overlap(c.bbox, gt) or _overlap(c.bbox, _flip(gt))  # noqa: E731
            if any(c.kind == kind and near(c) for c in r.candidates):
                tp += 1
            else:
                fn += 1
            fp += sum(not near(c) for c in r.candidates)
        out[kind] = {"cards": tp + fn, "recall": tp / max(tp + fn, 1), "false_candidates": fp,
                     "false_candidates_per_card": fp / max(tp + fn, 1), "skipped_detection_failure": skipped}
    clean_fp = cards = 0
    for s in range(n_per_kind):
        p = make_sample(40_000 + s)
        d = detect_card(p.image)
        if d.corners is None or corner_error(d.corners, order_corners(p.corners)) >= OK_PX:
            continue
        cards += 1
        clean_fp += len(detect_defects(warp_card(p.image, d.corners)).candidates)
    out["clean_cards"] = {"cards": cards, "false_candidates": clean_fp, "per_card": clean_fp / max(cards, 1)}
    return out


def eval_ocr(n: int) -> dict:
    from cardvision.ocr import run_ocr
    name_ok = num_ok = done = 0
    ms = []
    for s in range(n):
        p = make_sample(50_000 + s)
        d = detect_card(p.image)
        if d.corners is None or corner_error(d.corners, order_corners(p.corners)) >= OK_PX:
            continue
        t0 = time.perf_counter()
        md = run_ocr(warp_card(p.image, d.corners))
        ms.append(1000 * (time.perf_counter() - t0))
        done += 1
        name_ok += bool(md.name and md.name[0].strip().lower() == p.card.name.lower())
        num_ok += bool(md.number and md.number[0] == p.card.number)
    return {"cards": done, "name_exact_rate": name_ok / max(done, 1), "number_exact_rate": num_ok / max(done, 1),
            "median_ms_incl_180_retry": float(np.median(ms)) if ms else None}


def eval_similarity(n: int) -> dict:
    from cardvision.similarity import ReferenceIndex
    idx = ReferenceIndex(ROOT / "data" / "reference").build()
    top1 = top3 = done = 0
    margins = []
    for s in range(n):
        i = s % 24
        rng = np.random.default_rng(1000 + i)  # identical seed => same design as reference i
        name = NAMES[i % len(NAMES)]
        from scripts.generate_samples import OFF_CENTRE
        card = make_card(rng, borders=OFF_CENTRE.get(i), name=name, number=f"{i + 1:03d}/200", palette_index=i % 5)
        p = make_photo(card, np.random.default_rng(60_000 + s))
        d = detect_card(p.image)
        if d.corners is None or corner_error(d.corners, order_corners(p.corners)) >= OK_PX:
            continue
        done += 1
        res = idx.search(warp_card(p.image, d.corners), 3)
        want = f"{i + 1:03d}_{name.replace(' ', '_')}"
        top1 += res[0].name == want
        top3 += want in [m.name for m in res]
        margins.append(res[0].similarity - res[1].similarity)
    return {"queries": done, "gallery": len(idx.paths), "top1": top1 / max(done, 1), "top3": top3 / max(done, 1),
            "median_top1_top2_margin": float(np.median(margins)) if margins else None}


def write_md(res: dict) -> None:
    g, c, fa, df = res["geometry"]["detection"], res["geometry"]["centring"], res["full_art"], res["defects"]
    L = ["# Evaluation results", "",
         f"Generated by `scripts/evaluate.py` on {res['meta']['date']} ({res['meta']['platform']}, CPU only). "
         "All inputs are **synthetic** photographs with exact ground truth; see the README for what this does "
         "and does not tell you about real photographs.", "",
         "## Card detection and perspective correction", "",
         f"{res['geometry']['n']} simulated photos (rotation +/-25 deg, perspective jitter up to 6%, lighting "
         "gradients up to 35%, Gaussian noise, four background types). A detection is correct when the mean "
         f"corner error is below {OK_PX:.0f} px.", "",
         "| Metric | Value |", "|---|---|",
         f"| Success rate (all) | {g['success_rate']:.1%} |",
         f"| Success rate, border/background contrast dE >= 25 (n={g['n_contrast_ge_25']}) | {g['success_rate_contrast_ge_25']:.1%} |",
         f"| Success rate, contrast dE < 25 (n={g['n_contrast_lt_25']}) | {g['success_rate_contrast_lt_25']:.1%} |",
         f"| Corner error median / p95 / max (successful) | {g['corner_err_px_median']:.2f} / {g['corner_err_px_p95']:.2f} / {g['corner_err_px_max']:.2f} px |",
         f"| Failures flagged as low confidence | {g['failures_flagged_low_confidence']} of {g['failures']} |",
         f"| Correct detections wrongly flagged as low confidence | {g['successes_flagged_low_confidence']} of {round(g['success_rate'] * res['geometry']['n'])} |",
         f"| Median detection time | {g['median_ms']:.0f} ms |", "",
         "Failure examples (contrast = Delta E between printed border and background):", "",
         "| seed | corner err px | confidence | contrast | background |", "|---|---|---|---|---|"]
    L += [f"| {r['seed']} | {r['corner_err']} | {r['conf']} | {r['contrast']} | {r['background']} |"
          for r in g["failure_examples"]]
    L += ["", "## Centring", "",
          f"Measured on the {c['n_measured']} correctly detected cards. Card space is 630 x 880 px (1 px ~ "
          f"{MM_PER_PX:.3f} mm).", "",
          "| Metric | Value |", "|---|---|",
          f"| Marked reliable | {c['reliable_rate']:.1%} |",
          f"| Border width MAE | {c['width_mae_px']:.2f} px ({c['width_mae_mm']:.2f} mm) |",
          f"| Border width bias (mean signed error) | {c['width_bias_px']:+.2f} px |",
          f"| Border width p95 / max abs error | {c['width_p95_abs_px']:.2f} / {c['width_max_abs_px']:.2f} px |",
          f"| L/R ratio MAE (percentage points) | {c['lr_ratio_mae_pts']:.2f} (p95 {c['lr_ratio_p95_pts']:.2f}) |",
          f"| T/B ratio MAE (percentage points) | {c['tb_ratio_mae_pts']:.2f} |",
          f"| Full-art cards correctly flagged as unmeasurable (n={fa['n']}) | {fa['flagged_unreliable_rate']:.1%} |",
          "", "## Candidate defects", "",
          "A defect counts as found if a candidate of the same kind overlaps its ground-truth box (6 px tolerance). "
          "A false candidate is one overlapping no injected defect.", "",
          "| Kind | Cards | Recall | False candidates / card |", "|---|---|---|---|"]
    for k in ("corner_wear", "edge_whitening", "surface_scratch"):
        v = df[k]
        L.append(f"| {k.replace('_', ' ')} | {v['cards']} | {v['recall']:.1%} | {v['false_candidates_per_card']:.2f} |")
    L.append(f"| clean cards (no defect) | {df['clean_cards']['cards']} | - | {df['clean_cards']['per_card']:.2f} |")
    if "ocr" in res:
        o = res["ocr"]
        L += ["", "## OCR (EasyOCR, pretrained, English)", "",
              f"{o['cards']} cards. Exact name match {o['name_exact_rate']:.1%}, exact number match "
              f"{o['number_exact_rate']:.1%}. Median {o['median_ms_incl_180_retry']:.0f} ms per card on CPU "
              "including the 180-degree retry. Synthetic text uses clean OpenCV Hershey fonts, so these rates are "
              "an upper bound for stylised real-card typography."]
    if "similarity" in res:
        s = res["similarity"]
        L += ["", "## Visual similarity (CLIP ViT-B/32, OpenAI weights, frozen)", "",
              f"{s['queries']} simulated photos queried against a {s['gallery']}-image synthetic gallery. "
              f"Top-1 {s['top1']:.1%}, top-3 {s['top3']:.1%}. Median cosine margin between the top two matches: "
              f"{s['median_top1_top2_margin']:.3f}, i.e. scores are compressed and a small gallery of similar "
              "templates is close to the limit of what frozen CLIP separates reliably."]
    (DOCS / "EVALUATION.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", action="store_true", help="also evaluate OCR and CLIP")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    t = time.time()
    res = {"meta": {"date": time.strftime("%Y-%m-%d"), "platform": f"{platform.system()} {platform.machine()}, "
                    f"Python {platform.python_version()}"}}
    res["geometry"] = eval_geometry(a.n)
    res["full_art"] = eval_full_art(50)
    res["defects"] = eval_defects(60)
    if a.models:
        res["ocr"] = eval_ocr(40)
        res["similarity"] = eval_similarity(48)
    res["meta"]["runtime_s"] = round(time.time() - t, 1)
    (DOCS / "evaluation_results.json").write_text(json.dumps(res, indent=2))
    write_md(res)
    print((DOCS / "EVALUATION.md").read_text())


if __name__ == "__main__":
    main()
