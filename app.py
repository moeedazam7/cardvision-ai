"""CardVision AI - human-in-the-loop trading card inspection dashboard (Streamlit)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from cardvision import __version__
from cardvision.centering import SIDES, draw_centring, manual_centring
from cardvision.defects import draw_defects, zoom
from cardvision.detection import draw_outline
from cardvision.pipeline import analyse_side
from cardvision.report import DISCLAIMER, build_report, to_json, to_pdf
from cardvision.review import ReviewStore

ROOT = Path(__file__).parent
SAMPLES = ROOT / "data" / "samples"
REFERENCE = ROOT / "data" / "reference"
REAL = ROOT / "data" / "real"
DB = ROOT / "data" / "reviews.sqlite"
GRADES = ["Not graded"] + [str(g) for g in (10, 9.5, 9, 8.5, 8, 7.5, 7, 6.5, 6, 5.5, 5, 4, 3, 2, 1)]

st.set_page_config(page_title="CardVision AI", page_icon="🔍", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root { --ink:#1C2530; --table:#EEF1F3; --instr:#1F5FAE; --cand:#B9780A; --conf:#2E7D4F; --rej:#8A94A0; }
html, body, [class*="css"], .stMarkdown, .stText { font-family:'IBM Plex Sans',system-ui,sans-serif; }
.stApp { background:var(--table); color:var(--ink); }
h1 { font-weight:600; letter-spacing:-0.01em; }
.measure { font-variant-numeric:tabular-nums; font-size:2.1rem; font-weight:600; color:var(--instr); line-height:1.1; }
.measure small { font-size:0.95rem; color:var(--ink); font-weight:400; }
.flag { border-left:4px solid var(--cand); background:#FFF7E6; padding:.5rem .75rem; margin:.4rem 0; }
.ok { border-left:4px solid var(--conf); background:#EAF5EE; padding:.5rem .75rem; margin:.4rem 0; }
.pill { display:inline-block; padding:.05rem .5rem; border-radius:3px; font-size:.8rem; font-weight:500; color:#fff; }
.pill.candidate { background:var(--cand); } .pill.accepted, .pill.corrected { background:var(--conf); }
.pill.rejected { background:var(--rej); }
.legend { font-size:.85rem; }
</style>
""", unsafe_allow_html=True)


def rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode(data: bytes) -> np.ndarray | None:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is not None and max(img.shape[:2]) > 2400:  # bound CPU time on large phone photos
        s = 2400 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


# Streamlit Community Cloud mounts apps under /mount/src. Its memory cannot hold EasyOCR and CLIP
# together (EasyOCR alone peaked at ~2.3 GB RSS in local measurement), so there only one loads at a time.
LOW_MEMORY = os.environ.get("CARDVISION_LOW_MEMORY", "1" if Path("/mount/src").exists() else "0") == "1"


@st.cache_resource(show_spinner="Loading OCR model (first run downloads ~100 MB)...")
def ocr_ready():
    from cardvision.ocr import get_reader
    return get_reader()


@st.cache_resource(show_spinner="Loading CLIP and indexing the reference set...")
def ref_index():
    from cardvision.similarity import ReferenceIndex
    return ReferenceIndex(REFERENCE).build()


@st.cache_data(show_spinner=False, max_entries=8)
def cached_ocr(key: str, card: np.ndarray):
    from cardvision.ocr import run_ocr
    ocr_ready()
    return run_ocr(card).to_dict()


@st.cache_data(show_spinner=False, max_entries=8)
def cached_similarity(key: str, card: np.ndarray):
    return [{"name": m.name, "path": m.path, "similarity": m.similarity} for m in ref_index().search(card, 5)]


# ---------------------------------------------------------------- sidebar: inputs
with st.sidebar:
    st.header("Card photographs")
    source = st.radio("Source", ["Bundled sample", "Real photo (CC)", "Upload"], horizontal=True)
    front_bytes = back_bytes = None
    if source == "Real photo (CC)":
        manifest = json.loads((REAL / "manifest.json").read_text())
        pick = st.selectbox("Photo", manifest, format_func=lambda m: f"{m['file'][:-4]}: {m['title'][5:60]}")
        front_bytes = (REAL / pick["file"]).read_bytes()
        st.caption(f"Wikimedia Commons, {pick['license']}. Author: {pick['author'][:80] or 'see source'}. "
                   f"[Source]({pick['source']}). No ground truth: see docs/REAL_WORLD.md.")
    elif source == "Bundled sample":
        names = sorted(p.name.replace("_front.jpg", "") for p in SAMPLES.glob("*_front.jpg"))
        pick = st.selectbox("Sample", names, format_func=lambda n: n.replace("sample_", "").replace("_", " "))
        front_bytes = (SAMPLES / f"{pick}_front.jpg").read_bytes()
        bp = SAMPLES / f"{pick}_back.jpg"
        back_bytes = bp.read_bytes() if bp.exists() else None
        st.caption("Samples are synthetic photographs generated with known ground truth "
                   "(scripts/generate_samples.py).")
    else:
        f = st.file_uploader("Front", type=["jpg", "jpeg", "png", "webp"])
        b = st.file_uploader("Back (optional)", type=["jpg", "jpeg", "png", "webp"])
        front_bytes = f.getvalue() if f else None
        back_bytes = b.getvalue() if b else None
        st.caption("Best results: card on a plain, contrasting background, whole card in frame, even light, "
                   "no sleeve glare.")
    st.divider()
    st.header("Optional models")
    if LOW_MEMORY:
        model = st.radio("Load one model", ["None", "OCR (EasyOCR)", "Similarity (CLIP)"],
                         help="Low-memory mode: the hosted demo cannot hold both models at once.")
        use_ocr, use_sim = model.startswith("OCR"), model.startswith("Similarity")
        if not use_ocr:
            ocr_ready.clear(); cached_ocr.clear()
        if not use_sim:
            ref_index.clear(); cached_similarity.clear()
        st.caption("Models load only when selected and run on CPU. The first load downloads pretrained weights "
                   "and can take a minute.")
    else:
        use_ocr = st.toggle("OCR metadata (EasyOCR)", value=True)
        use_sim = st.toggle("Similarity search (CLIP)", value=True)
        st.caption("Both run on CPU. First use downloads pretrained weights.")
    st.divider()
    st.markdown('<div class="legend"><span class="pill candidate">candidate</span> machine-proposed, '
                'unreviewed<br><span class="pill accepted">accepted</span> confirmed by reviewer<br>'
                '<span class="pill rejected">rejected</span> dismissed by reviewer</div>', unsafe_allow_html=True)

st.title("CardVision AI")
st.caption("Human-in-the-loop inspection assistant. It measures and flags; the grader decides. "
           f"Research prototype v{__version__}, not a validated grading system.")

if not front_bytes:
    st.info("Upload a front photograph in the sidebar, or switch to a bundled sample, to start an inspection.")
    st.stop()

sides_in = {"front": decode(front_bytes)}
if back_bytes:
    sides_in["back"] = decode(back_bytes)
if sides_in["front"] is None:
    st.error("The front file could not be read as an image. Use JPG, PNG or WEBP.")
    st.stop()

job = hashlib.sha1(front_bytes + (back_bytes or b"")).hexdigest()[:12]
if st.session_state.get("job") != job:  # new card: reset reviewer overrides
    for k in list(st.session_state.keys()):
        if k.startswith(("corners_", "manual_", "dec_", "fix_", "w_")):
            del st.session_state[k]
    st.session_state["job"] = job

results = {}
for side, img in sides_in.items():
    if img is None:
        continue
    corners = st.session_state.get(f"corners_{side}")
    results[side] = analyse_side(img, None if corners is None else np.float32(corners))

tabs = st.tabs(["1 Detection", "2 Centring", "3 Defects", "4 Metadata", "5 Similarity", "6 Review & report"])

# ---------------------------------------------------------------- 1 detection
with tabs[0]:
    for side, r in results.items():
        st.subheader(side.title())
        d = r.detection
        manual = st.session_state.get(f"corners_{side}") is not None
        c1, c2 = st.columns(2)
        with c1:
            shown = draw_outline(r.original, r.corners) if r.corners is not None else r.original
            st.image(rgb(shown), caption="Original with detected outline", width="stretch")
        with c2:
            if r.card_norm is not None:
                st.image(rgb(r.card_norm), caption="Perspective-corrected, contrast-normalised (CLAHE)",
                         width="stretch")
        if manual:
            st.markdown('<div class="ok">Corners set manually by the reviewer.</div>', unsafe_allow_html=True)
        elif d.corners is None:
            st.markdown('<div class="flag">No card outline found. Enter the four corners below.</div>',
                        unsafe_allow_html=True)
        else:
            cls = "ok" if d.ok else "flag"
            st.markdown(f'<div class="{cls}">Detection confidence {d.confidence:.2f} via <b>{d.method}</b> '
                        f'segmentation. Aspect {d.scores.get("aspect")}, solidity {d.scores.get("solidity")}, '
                        f'area {d.scores.get("area_frac")}.' + "".join(f"<br>{n}" for n in d.notes) + "</div>",
                        unsafe_allow_html=True)
        with st.expander("Correct the outline manually"):
            h, w = r.original.shape[:2]
            base = r.corners if r.corners is not None else np.float32([[w*.2, h*.2], [w*.8, h*.2], [w*.8, h*.8], [w*.2, h*.8]])
            st.caption(f"Pixel coordinates in the original photo ({w} x {h}). Order: top-left, top-right, "
                       "bottom-right, bottom-left of the card as it should read upright.")
            vals = []
            cols = st.columns(4)
            for i, lab in enumerate(["TL", "TR", "BR", "BL"]):
                with cols[i]:
                    x = st.number_input(f"{lab} x", 0.0, float(w), float(base[i][0]), 1.0, key=f"cx_{side}_{i}")
                    y = st.number_input(f"{lab} y", 0.0, float(h), float(base[i][1]), 1.0, key=f"cy_{side}_{i}")
                    vals.append([x, y])
            b1, b2, b3 = st.columns(3)
            if b1.button("Apply corners", key=f"apply_{side}"):
                st.session_state[f"corners_{side}"] = vals
                st.rerun()
            # Flat scans with no visible background are the commonest real-world detection failure.
            if b3.button("Whole image is the card (scan)", key=f"full_{side}"):
                st.session_state[f"corners_{side}"] = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]
                st.rerun()
            if manual and b2.button("Revert to automatic", key=f"revert_{side}"):
                del st.session_state[f"corners_{side}"]
                st.rerun()
        st.caption(f"Timings: {r.timings}")

# ---------------------------------------------------------------- 2 centring
centring_final = {}
with tabs[1]:
    st.caption("Border widths are measured on the perspective-corrected card (630 x 880 px, about 0.1 mm/px). "
               "Ratios are left:right and top:bottom border share.")
    for side, r in results.items():
        if r.centring is None:
            continue
        st.subheader(side.title())
        cen = r.centring
        if st.session_state.get(f"manual_{side}"):
            cen = manual_centring({s: st.session_state[f"w_{side}_{s}"] for s in SIDES})
        centring_final[side] = cen
        c1, c2 = st.columns([1, 1.2])
        with c1:
            st.image(rgb(draw_centring(r.card_norm, cen)), width="stretch")
        with c2:
            if cen.lr and cen.tb:
                st.markdown(f'<div class="measure">{cen.lr[0]:.1f} / {cen.lr[1]:.1f} <small>left / right</small>'
                            f'</div><div class="measure">{cen.tb[0]:.1f} / {cen.tb[1]:.1f} <small>top / bottom'
                            '</small></div>', unsafe_allow_html=True)
            if cen.reliable:
                st.markdown(f'<div class="ok">Artwork border found on all four sides'
                            f'{" (manual widths)" if cen.manual else ""}.</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="flag"><b>Not reliable.</b> ' + " ".join(cen.notes) +
                            " The ratios above, if shown, should not be used without checking.</div>",
                            unsafe_allow_html=True)
            st.dataframe([{"side": s, "width px": None if m.width_px is None else round(m.width_px, 1),
                           "scanlines with edge": f"{m.found_frac:.0%}",
                           "spread px (MAD)": round(m.spread_px, 2) if np.isfinite(m.spread_px) else None,
                           "confidence": round(m.confidence, 2)} for s, m in cen.sides.items()],
                         hide_index=True, width="stretch")
            with st.expander("Adjust border widths manually"):
                auto = r.centring.widths()
                cols = st.columns(4)
                for i, s in enumerate(SIDES):
                    with cols[i]:
                        st.number_input(f"{s} px", 0.0, 300.0, float(round(auto[s] or 30.0, 1)), 0.5,
                                        key=f"w_{side}_{s}")
                b1, b2 = st.columns(2)
                if b1.button("Use manual widths", key=f"usew_{side}"):
                    st.session_state[f"manual_{side}"] = True
                    st.rerun()
                if st.session_state.get(f"manual_{side}") and b2.button("Use automatic", key=f"autow_{side}"):
                    st.session_state[f"manual_{side}"] = False
                    st.rerun()

# ---------------------------------------------------------------- 3 defects
with tabs[2]:
    st.caption("Everything below is a candidate from classical image analysis, not confirmed damage. "
               "Decide on each one in Review & report.")
    for side, r in results.items():
        if r.defects is None:
            continue
        st.subheader(side.title())
        for c in r.defects.candidates:
            c.status = st.session_state.get(f"dec_{side}_{c.id}", "candidate")
        c1, c2 = st.columns([1, 1.6])
        with c1:
            st.image(rgb(draw_defects(r.card_norm, r.defects.candidates)), width="stretch",
                     caption="Orange: corner wear, blue: edge whitening, magenta: surface line")
        with c2:
            if not r.defects.candidates:
                st.markdown('<div class="ok">No candidates above threshold. Absence of candidates is not '
                            'evidence of a flawless card; inspect physically.</div>', unsafe_allow_html=True)
            zcols = st.columns(3)
            for i, c in enumerate(r.defects.candidates):
                with zcols[i % 3]:
                    st.image(rgb(zoom(r.card_norm, c.bbox)), width="stretch")
                    st.markdown(f'<span class="pill {c.status}">{c.status}</span> **{c.id}** '
                                f'{c.kind.replace("_", " ")}, {c.location.replace("_", " ")}', unsafe_allow_html=True)
                    st.caption(f"{c.evidence}. Strength {c.score:.2f} (heuristic, not a probability).")
            for lim in r.defects.limitations:
                st.markdown(f'<div class="flag">{lim}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- 4 metadata
metadata = None
with tabs[3]:
    front = results.get("front")
    if not use_ocr:
        st.info("OCR is switched off in the sidebar.")
    elif front is None or front.card_norm is None:
        st.info("OCR needs a detected front card.")
    else:
        try:
            with st.spinner("Reading text..."):
                metadata = cached_ocr(job + str(st.session_state.get("corners_front")), front.card_norm)
        except ImportError:
            st.warning("EasyOCR is not installed in this deployment. Install `easyocr` to enable metadata extraction.")
            metadata = None
    if metadata:
        c1, c2 = st.columns([1, 1.2])
        with c1:
            rows = []
            for k in ("name", "number", "year"):
                v = metadata[k]
                rows.append({"field": k, "value": v["value"] if v else "not found",
                             "OCR confidence": v["confidence"] if v else None})
            st.dataframe(rows, hide_index=True, width="stretch")
            for n in metadata["notes"]:
                st.markdown(f'<div class="flag">{n}</div>', unsafe_allow_html=True)
        with c2:
            st.text_input("Proposed label (edit before saving)", metadata["proposed_label"], key="label")
            with st.expander("All OCR tokens"):
                st.dataframe(metadata["tokens"], hide_index=True, width="stretch")

# ---------------------------------------------------------------- 5 similarity
similar = None
with tabs[4]:
    front = results.get("front")
    st.caption("Nearest reference images by CLIP ViT-B/32 embedding (pretrained, not fine-tuned). "
               "This identifies a likely matching design. It is not authentication: a counterfeit is "
               "designed to look the same.")
    if not use_sim:
        st.info("Similarity search is switched off in the sidebar.")
    elif front is None or front.card is None:
        st.info("Similarity search needs a detected front card.")
    else:
        try:
            with st.spinner("Embedding and searching..."):
                similar = cached_similarity(job + str(st.session_state.get("corners_front")), front.card)
        except ImportError:
            st.warning("open_clip / torch are not installed in this deployment. Install them to enable similarity search.")
            similar = None
    if similar:
        cols = st.columns(len(similar) + 1)
        cols[0].image(rgb(front.card_norm), caption="Query", width="stretch")
        for col, m in zip(cols[1:], similar):
            col.image(rgb(cv2.imread(m["path"])), width="stretch",
                      caption=f"{m['name'].replace('_', ' ')}  cos {m['similarity']:.3f}")
        if len(similar) > 1 and similar[0]["similarity"] - similar[1]["similarity"] < 0.02:
            st.markdown('<div class="flag">Top two matches are within 0.02 cosine: treat the match as '
                        'ambiguous.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- 6 review & report
with tabs[5]:
    st.subheader("Reviewer decisions")
    findings = []
    for side, r in results.items():
        if r.defects is None:
            continue
        for c in r.defects.candidates:
            cols = st.columns([1.3, 1, 2])
            cols[0].markdown(f"**{side} {c.id}** {c.kind.replace('_', ' ')}, {c.location.replace('_', ' ')}")
            dec = cols[1].selectbox("Decision", ["candidate", "accepted", "rejected", "corrected"],
                                    key=f"dec_{side}_{c.id}", label_visibility="collapsed")
            fix = cols[2].text_input("Correction", key=f"fix_{side}_{c.id}", label_visibility="collapsed",
                                     placeholder="If corrected: what is it really? e.g. print line, not scratch",
                                     disabled=dec != "corrected")
            findings.append(c.to_dict() | {"side": side, "status": dec,
                                           "correction": fix if dec == "corrected" else ""})
    if not findings:
        st.caption("No machine candidates to review.")
    missed = st.text_area("Defects found by the reviewer that the system missed",
                          placeholder="One per line, e.g. front: soft crease near bottom-left")
    c1, c2, c3 = st.columns(3)
    reviewer = c1.text_input("Reviewer")
    grade = c2.selectbox("Final grade (human-assigned)", GRADES)
    label = c3.text_input("Card label", st.session_state.get("label", "Unknown card"))
    notes = st.text_area("Reviewer notes")

    pending = sum(f["status"] == "candidate" for f in findings)
    if pending:
        st.markdown(f'<div class="flag">{pending} candidate(s) still undecided.</div>', unsafe_allow_html=True)

    automated = {"sides": {}, "metadata": metadata, "similarity": [
        {k: v for k, v in m.items() if k != "path"} for m in (similar or [])]}
    for side, r in results.items():
        automated["sides"][side] = {
            "detection": {"method": r.detection.method, "confidence": round(r.detection.confidence, 3),
                          "scores": r.detection.scores, "manual": st.session_state.get(f"corners_{side}") is not None,
                          "corners": None if r.corners is None else np.round(r.corners, 1).tolist()},
            "centring": centring_final[side].to_dict() if side in centring_final else None,
            "defect_candidates": [c.to_dict() for c in r.defects.candidates] if r.defects else [],
            "limitations": r.defects.limitations if r.defects else [],
            "timings_ms": r.timings,
        }
    human = {"findings": findings,
             "reviewer_added": [l.strip() for l in missed.splitlines() if l.strip()],
             "manual_centring": {s: bool(st.session_state.get(f"manual_{s}")) for s in results}}
    final_grade = None if grade == "Not graded" else grade

    if st.button("Save inspection record", type="primary", disabled=not reviewer):
        rid = ReviewStore(DB).save(automated, human, reviewer, label, notes, final_grade, __version__)
        st.session_state["record_id"] = rid
        st.success(f"Saved inspection record {rid}.")
    if not reviewer:
        st.caption("Enter a reviewer name to save the record.")

    report = build_report(automated, human, reviewer, notes, final_grade, label, st.session_state.get("record_id"))
    imgs = {}
    if results["front"].card_norm is not None:
        imgs["Front, corrected"] = results["front"].card_norm
        imgs["Front, candidates"] = draw_defects(results["front"].card_norm, results["front"].defects.candidates)
        if "front" in centring_final:
            imgs["Front, centring"] = draw_centring(results["front"].card_norm, centring_final["front"])
    d1, d2 = st.columns(2)
    d1.download_button("Download report (JSON)", to_json(report), f"inspection_{job}.json", "application/json")
    d2.download_button("Download report (PDF)", to_pdf(report, imgs), f"inspection_{job}.pdf", "application/pdf")
    st.caption(DISCLAIMER)

    with st.expander("Saved inspection records"):
        st.dataframe(ReviewStore(DB).list(), hide_index=True, width="stretch")
