# CardVision AI: human-in-the-loop trading card inspection assistant

CardVision AI is an independent computer vision research prototype that helps a professional trading-card grader inspect a card. It finds the card in a photograph, corrects perspective, measures centring, flags candidate corner, edge and surface defects, reads printed metadata, and retrieves visually similar reference cards. Every output comes with its evidence and limitations. The grader accepts, rejects or corrects each finding, and assigns the grade.

**Live demo:** https://cardvision-ai-demo.streamlit.app (Streamlit Community Cloud, CPU, low-memory mode: one model at a time; first model load takes about a minute).

It is **not** a production or commercially validated grading system. It does not assign grades, and it does not authenticate cards. It is a personal portfolio project: it is not affiliated with, endorsed by or built with data from any grading company or university.

![Pipeline on a synthetic multi-defect sample](docs/img/pipeline.png)

## What is genuinely implemented

| Stage | Technique | Learned model? |
|---|---|---|
| Card detection | Lab background model (least-squares plane per channel) with Otsu segmentation, plus Canny edge segmentation. Line fitting per side (Huber) and line intersection for sub-pixel corners of rounded cards. Candidate scoring on aspect, solidity and area. Confidence is lowered when the ring outside the outline does not look like background, when the outline has sharp (not die-cut rounded) corners, or when a second separate card-like object is present. | No |
| Perspective correction | Homography to a canonical 630 x 880 px card (about 0.1 mm/px). CLAHE for display. | No |
| Centring | Scanlines from each edge through the central 60% of each side. Lab distance to the sampled border colour, a run-length rule, and sub-pixel half-height interpolation. Per-side median, MAD spread and confidence. Refuses to measure full-art and borderless cards. | No |
| Candidate defects | Corner and edge "exposed stock" test (near-neutral, not dark, far in Delta E from the border colour) on the outer band of the card. Surface lines from a morphological white top-hat with a robust hysteresis threshold and long/thin geometry filtering. | No |
| Metadata | EasyOCR (CRAFT detector + CRNN recogniser) with rule-based parsing of name, `NNN/NNN` number and year. Retries at 180 degrees. | Pretrained, used as-is |
| Similarity | CLIP ViT-B/32 (OpenAI weights via open_clip) image embeddings with cosine nearest neighbours over a cached reference gallery. | Pretrained, frozen |
| Human review | Accept, reject or correct per candidate. Reviewer-added missed defects, notes and a human-only grade. SQLite audit store keeps automated output and human decisions in separate columns. JSON and PDF reports. | n/a |

No model in this repository was trained or fine-tuned. No paid APIs or LLMs are used. Everything runs on CPU.

## Measured results (synthetic data)

All numbers below come from `scripts/evaluate.py` with fixed seeds, on synthetic photographs whose geometry and defects are known exactly. Full tables and failure examples are in [docs/EVALUATION.md](docs/EVALUATION.md).

| Area | Result |
|---|---|
| Detection, 200 photos (rotation up to 25 deg, perspective, lighting gradients, 4 backgrounds) | 84.0% within 5 px. 90.3% when border/background Delta E >= 25, 0% below (n=14) |
| Corner accuracy (successful detections) | median 1.11 px, p95 2.89 px, max 3.61 px |
| Detection failures flagged as low confidence | 31 of 32 (0 of 168 correct detections flagged). Development data, see note below |
| Centring border width (168 cards) | MAE 0.76 px (0.08 mm), bias -0.28 px, p95 1.91 px |
| Centring ratio | L/R MAE 0.84 points (p95 1.36), T/B MAE 0.79 points |
| Full-art cards refused (not measured) | 50 of 50 |
| Corner wear / edge whitening recall | 100% (51 cards) / 100% (50 cards), 0 false candidates |
| Surface scratch recall | 45.8% (48 cards). Misses are mostly scratches over light artwork |
| False candidates on clean cards | 0.04 per card |
| OCR exact name / number (34 cards) | 100% / 100%, median 3.4 s per card on CPU |
| CLIP retrieval, 44 photos vs 24-design gallery | top-1 93.2%, top-3 97.7%, median top-1/top-2 margin 0.015 |

**Development data, not a holdout.** The confidence cues were designed after inspecting failures on these same 200 seeded photos, and the flag rate above is measured on them. There is no independent holdout set, so the 31 of 32 figure is optimistic. Detection, centring, defect, OCR and CLIP numbers come from the same fixed seeds that were used during development.

**What these numbers do and do not show.** Synthetic cards give exact ground truth, which is what makes centring and perspective accuracy measurable at the sub-millimetre level. They are also easier than real cards in four ways:
- clean printed borders;
- Hershey-font text;
- defects drawn by the generator's own rules;
- no sleeves, glare, holo foil or print variation.

The defect results in particular test whether the detectors find the defects they were designed for. They are not an estimate of real-world recall. Validating on annotated real photographs is the first item on the [roadmap](docs/ROADMAP.md).

## Real photographs (qualitative, no ground truth)

The unchanged pipeline was run on 18 openly licensed real images from Wikimedia Commons: flat scans, museum and phone photos, a graded slab, multi-card scenes, holo and vintage cards. Sources and licences are in [data/real/manifest.json](data/real/manifest.json). Nobody measured these cards, so [docs/REAL_WORLD.md](docs/REAL_WORLD.md) reports visual verdicts, not accuracy figures.

| Detection outcome (visual verdict) | Images |
|---|---|
| Correct outline, not flagged | 5 of 18 |
| Correct outline, flagged anyway (false alarm) | 2 |
| Wrong outline, flagged low confidence | 11 |
| Wrong outline, not flagged | 0 |

![Detection on 18 real images](docs/img/real_overview.jpg)

What the real images show:
- Detection works for a single card that contrasts with its background, including inside a slab. It fails on flat scans with no background (5 of 6), landscape cards and multi-card photos. These failures are flagged, and the app has a one-click "whole image is the card" fix for scans.
- The "separate card-like object" cue was added after seeing three confidently wrong multi-card results here, so the 0 unflagged errors above is an in-sample result on development data, not a holdout. It needs checking on new photos.
- Centring measures to the first strong colour change. On many real designs that is a design element, not the print border, so real-card centring needs a grader to confirm the boundary.
- Surface candidates fire on holo, halftone and texture. Genuine corner wear on a cream-bordered vintage card was missed.
- OCR often proposes the team or set name instead of the player. The 100% synthetic OCR rate does not transfer.
- The similarity gallery holds only synthetic designs, so similarity was not evaluated on real cards.

The **Real photo (CC)** source in the app sidebar loads these images.

## Known failure cases and limitations

- **Low border/background contrast.** A black-bordered card on a dark mat, or a blue card on blue cloth: the detector locks onto the inner printed frame. Detection still fails here, but 31 of 32 such failures are now flagged as low confidence: by the outside-ring check, or, for black-on-dark, by the sharp-corner check (a printed frame has square corners, a die-cut card rounded ones). Square-cut vintage cards also trip the sharp-corner check, so they get flagged even when correct. Use a contrasting background, or correct the corners manually in the Detection tab.
- **Orientation.** Geometry cannot tell a card from its 180-degree rotation. OCR retries rotated and reports when the image was likely upside down. Centring ratios are swapped, not wrong.
- **Centring** needs a printed border with a consistent colour. Full-art, borderless and heavily textured borders are flagged as unreliable (100% of full-art synthetic cards in evaluation), never given an invented ratio.
- **Whitening tests** cannot separate wear from a white or very light printed border. The UI says so for each affected side.
- **Surface candidates** come from a brightness filter:
  - bright thin artwork (text, hairlines, foil sparkle) can trigger false candidates;
  - scratches over light artwork have low contrast and are often missed;
  - near-axis-aligned lines are suppressed as probable printed frame lines;
  - dark scratches, dents, creases and gloss defects are not modelled.

  Surface inspection really needs raking light, or comparison against a reference scan.
- **Resolution.** At 630 px card width, the smallest reliable defect is a few pixels, about 0.3 mm. A higher capture resolution changes this directly.
- **Flat scans, landscape cards and multi-card photos** are not handled automatically (see the real-photo results). All were flagged in testing; correct them manually.
- **OCR** rates are measured on clean synthetic fonts. On real cards the name rule often picks the team or set name.
- **Similarity is not authentication.** It answers "which reference design does this look like", and counterfeits are designed to look the same. Frozen CLIP's top-1/top-2 margin is small on similar templates, and the UI flags ambiguous matches.

## Architecture

```mermaid
flowchart LR
    A[Front / back photo] --> B[detection.py<br/>segment, fit sides, score]
    B -- corners --> C[warp to 630x880<br/>+ CLAHE]
    M[Manual corners] -.override.-> C
    C --> D[centering.py<br/>scanline border widths]
    W[Manual widths] -.override.-> D
    C --> E[defects.py<br/>corner / edge / surface candidates]
    C --> F[ocr.py<br/>EasyOCR + parsing]
    C --> G[similarity.py<br/>CLIP + cosine kNN]
    D & E & F & G --> H[app.py<br/>Streamlit inspection dashboard]
    H --> R[Reviewer decisions<br/>accept / reject / correct + grade]
    R --> S[(review.py<br/>SQLite)]
    R --> P[report.py<br/>JSON + PDF]
```

```
cardvision/
  synthetic.py    synthetic card + photo generator with exact ground truth
  detection.py    card detection, perspective correction, normalisation
  centering.py    border-width measurement, reliability, manual override
  defects.py      candidate corner wear / edge whitening / surface lines
  ocr.py          EasyOCR wrapper + metadata parsing
  similarity.py   CLIP reference index and search
  pipeline.py     per-side orchestration with timings
  review.py       SQLite review records
  report.py       JSON / PDF inspection report
app.py            Streamlit dashboard
scripts/          generate_samples.py, evaluate.py, evaluate_real.py, make_figures.py
tests/            pytest suite (fast CV tests + opt-in model tests)
data/             reference gallery and sample photos (synthetic), real/ (18 openly licensed photos + manifest)
docs/             EVALUATION.md, REAL_WORLD.md, ROADMAP.md, DEMO_SCRIPT.md, images
```

## Screenshots

| Detection | Centring |
|---|---|
| ![](docs/img/app_detection.jpg) | ![](docs/img/app_centring.jpg) |
| **Candidate defects** | **Human review** |
| ![](docs/img/app_defects.jpg) | ![](docs/img/app_review.jpg) |

## Installation

Requires Python 3.11 (3.10 to 3.12 should work). About 2 GB of disk for PyTorch and the model weights.

```bash
python3.11 -m venv .venv
```
```bash
source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```
```bash
streamlit run app.py
```

The first run downloads the EasyOCR weights (about 100 MB) and CLIP ViT-B/32 (about 350 MB), then caches the reference embeddings. OCR and similarity can be switched off in the sidebar for a fast, classical-CV-only session.

Regenerate the bundled synthetic data, figures and evaluation:

```bash
python scripts/generate_samples.py
```
```bash
python scripts/evaluate.py --models
```
```bash
python scripts/evaluate_real.py --models
```
```bash
python scripts/make_figures.py
```

## Tests

```bash
pytest
```

This runs the fast suite: detection, centring, full-art flagging, defects, review store, reports, and OCR parsing. The suite also includes a test that pins a known failure case, so a regression or an improvement both show up. To include the tests that need downloaded model weights (OCR reads the synthetic card, CLIP top-1 on all bundled samples):

```bash
RUN_MODEL_TESTS=1 pytest
```

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub, without `.venv`, which is already covered by `.gitignore`.
2. On share.streamlit.io, create an app: main file `app.py`. Under advanced settings, choose Python 3.11.
3. `requirements.txt` is installed automatically. It pulls CPU-only PyTorch wheels, which avoids several GB of unused CUDA libraries. `.streamlit/config.toml` sets the theme and the upload limit. No system packages are needed because OpenCV is the headless build.

Memory: EasyOCR alone peaked at about 2.3 GB resident in local measurement (macOS, CPU), mostly in the CRAFT text detector. That is too close to Community Cloud's memory limit to hold OCR and CLIP together. The app detects Community Cloud (or `CARDVISION_LOW_MEMORY=1`) and switches to **low-memory mode**: no model loads at start, the sidebar offers one model at a time, and switching releases the other. The classical CV pipeline needs about 150 MB. If OCR still exceeds the limit, the app keeps working without it: remove `easyocr` from the requirements and the OCR tab shows an install message instead of failing.

Review records are written to local SQLite, which is ephemeral on Community Cloud: download the JSON or PDF report for anything you need to keep.

## Responsible use

- Outputs are labelled as candidates or measurements. Only a human can confirm a finding or assign a grade, and the report records who did.
- Visual similarity is presented as retrieval, never authentication.
- Quantitative evaluation is on synthetic data and is described as such. Real photographs are reported qualitatively, with no accuracy figures, because they have no ground truth.
- The interface and synthetic card designs are original and do not imitate any grading company's branding or any real card brand.

## Further documents

- [docs/EVALUATION.md](docs/EVALUATION.md): full measured results and failure examples (synthetic).
- [docs/REAL_WORLD.md](docs/REAL_WORLD.md): qualitative results on 18 real photographs.
- [docs/ROADMAP.md](docs/ROADMAP.md): research roadmap covering annotated datasets, supervised defect detection, fine-tuning and MLOps.
- [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md): 90-second demonstration script.

## AI-assisted development

This project was built with substantial help from an AI coding assistant (Claude, by Anthropic), which wrote much of the code and documentation under my direction. I set the requirements, reviewed the outputs and checked the results. The application itself uses no LLM: every result comes from the classical OpenCV pipeline or the pretrained EasyOCR and CLIP models listed above.

## Licence and image credits

The source code is under the MIT licence ([LICENSE](LICENSE)). The images are not covered by it.

The 18 real photographs in `data/real/` come from Wikimedia Commons. Each keeps its own licence: public domain, CC0, Flickr "no known copyright restrictions", CC BY 2.0, CC BY 4.0 or CC BY-SA 4.0. [CREDITS.md](CREDITS.md) lists each file with its title, author, source page, licence and changes; the same data is in [data/real/manifest.json](data/real/manifest.json). The changes are a Commons thumbnail resize and, for one file, PNG-to-JPEG re-encoding. The annotated sheets in `docs/real/` and `docs/img/real_overview.jpg` are adaptations of these photographs. Each is offered under the licence of the photograph(s) it contains, so adaptations of CC BY-SA 4.0 images are CC BY-SA 4.0.

The Commons licences cover the photographs. The printed card designs shown in them may belong to their publishers. They are included only as research test images. Licence status was checked on Commons on 20 December 2026; one image marked as still copyrighted in the US was removed. All other images in the repository are synthetic and generated by this code.
