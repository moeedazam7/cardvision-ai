# Real-world evaluation (qualitative)

This is separate from the synthetic evaluation in [EVALUATION.md](EVALUATION.md). These real images
have **no verified ground truth**: nobody measured their corners, borders or defects. So this page
reports what the pipeline produced and a visual verdict from looking at each annotated result. It
gives no accuracy percentages for centring or defects, because there is nothing to compute them
against.

Reproduce: `python scripts/evaluate_real.py --models` writes one annotated sheet per image to
`docs/real/` (photo with outline | centring overlay | defect candidates) and the raw outputs to
`docs/real/results.json`.

## Data

18 openly licensed images from Wikimedia Commons, listed with source URL, author and licence in
[`data/real/manifest.json`](../data/real/manifest.json). Licences: public domain, CC0, CC BY 2.0/4.0
and CC BY-SA 4.0. The images were chosen to cover different conditions, not to suit the pipeline,
and none of them was used to tune any parameter before this run. They are:

| Kind | Images |
|---|---|
| Flat scans: the card fills the frame, no background | 02, 04, 05, 06, 14, 18 |
| Single card photographed on a background (museum, archive, phone) | 09, 10, 12, 19, 20 |
| Card inside a graded slab | 13 |
| Several cards or a non-card scene | 01, 03 (a display box of packs), 08, 15, 16, 17 |

They include vintage tobacco cards with worn corners, modern chrome and holographic cards, a card
back, landscape-format cards, a dark wooden table, a phone photo on blue cloth and a museum
lightbox. There are only 18 images: this is a qualitative check, not a benchmark. A 19th image (a 1933 Dutch
cigarette card) was removed before publishing because Commons marks it as still copyrighted in the US.

![Detection on all 18 real images](img/real_overview.jpg)

## Card detection

Verdict from visual inspection of each outline: is it on the physical edge of the intended card?

| Outcome | Images | Count |
|---|---|---|
| Correct outline, not flagged | 09, 10, 13, 19, 20 | 5 |
| Correct outline, but flagged low confidence (false alarm) | 04 (flat scan), 12 (narrow vintage card, square corners) | 2 |
| Wrong outline, flagged low confidence | 01, 02, 03, 05, 06, 08, 14, 15, 16, 17, 18 | 11 |
| Wrong outline, **not** flagged | none | 0 |

What this shows:

- **Flat scans fail.** The detector looks for a card that stands out from a background. In a scan
  with no background it locks onto a face or a printed panel. Five of the six scans fail like this.
  All five are flagged. The app now has a one-click **"Whole image is the card (scan)"** correction
  for this case.
- **Landscape cards** (02) are not handled: the warp assumes a portrait card. A reviewer can fix
  this by entering corners in the right order, but the detector does not.
- **Multi-card photos** (01, 15, 16, 17) and the non-card scene (03) cannot be resolved
  automatically. The pipeline does not know which card is meant.
- **Where it works:** a single card with clear contrast against its background, including inside a
  graded slab (13) and a card back on a grey table (19).

### The confidently wrong detections (reliability work)

The synthetic evaluation had 8 photos where detection was wrong but confidence was ≥ 0.5. All 8
were the inner printed frame of a dark-bordered card on a dark background, which has the right
shape and aspect ratio. Two generic cues were added to the confidence. Neither changes which outline
is chosen; they only lower confidence and add a note for the reviewer:

1. **Corner rounding.** Die-cut cards have rounded corners, so the contour stays away from the
   point where the fitted sides meet (gap of 0.014 to 0.076 of card width on correct synthetic
   detections). A printed frame has sharp corners (gap 0.0008 to 0.0021 on the wrong ones). A gap
   below 0.006 multiplies confidence by 0.45. On the 200 synthetic photos this moved confident
   errors from 8 to 1. Those 200 photos are the same development set the cue was designed on, not a
   holdout. No correct detection was flagged.
2. **Separate card-like objects.** If another card-shaped candidate (confidence ≥ 0.5) exists that
   neither contains nor is contained by the chosen outline, confidence is multiplied by 0.6. This
   has no effect on synthetic data (one card per photo).

Honest caveats:

- The second cue was designed **after** looking at these real failures (01, 03 and 17 were
  confidently wrong with the first cue alone). So "0 unflagged errors" on this set is in-sample:
  these are development images, not an independent holdout set. It
  needs checking on new real photos.
- Corner rounding also fires on genuinely square-cut vintage cards and on scans cropped at the card
  edge. That causes the two false alarms (04, 12). The note says so, and the reviewer confirms with
  one click.
- The synthetic remaining confident error (seed 126) is a partially correct outline.

## Centring

Centring is only meaningful when detection is right, so this covers 04, 09, 10, 12, 13, 19 and 20.

- The algorithm measures from the card edge to the **first strong colour change**. On many real
  designs that is a design element, not the printed border. Examples: the caption panel under the
  photo on 13 (measured T/B 33/67), and the inner frame and banner on 20 (36.5/63.5). Neither is a
  print-centring error.
- The reliability flag reported "not reliable" for 6 of these 7. The exception was 13, where the
  number is consistent but measures the photo window, not the card's printed border. On real cards
  the right inner boundary depends on the design, and a grader has to choose it. The manual
  width-adjustment panel exists for this.
- No centring number from real images should be quoted as accurate: there is no ground truth.

## Defect candidates

There is no ground truth, so this is a visual check of where candidates appear:

- **Surface-line candidates fire on texture and artwork:** holographic patterns (18: 47 candidates),
  halftone dots, wood grain and stacked card edges. They rarely mark real scratches. On real
  artwork the surface detector is mostly noise.
- **Genuine wear can be missed.** The worn, rounded corners of the vintage card in 12 produced no
  corner-wear candidate. That is because the detector looks for whitening against a coloured
  border, and 12 has a cream border with no colour contrast.
- Edge-whitening candidates on flat scans often sit on the scan crop line, not on card damage.

These are exactly the cases the candidate/confirmed split is for: every candidate needs a human
decision.

## OCR (EasyOCR, pretrained, unchanged)

| Image | Proposed name | Comment |
|---|---|---|
| 04 | ZENITHS | Team name picked instead of the player (AL LESLIE). The name rule prefers the largest text. |
| 12 | U: S: BLOOMER GIRLS | Team line instead of player (Mabel Bohle). |
| 13 | JoKn MALANGONE Yankees de Rivieres | Player found, with OCR noise. |
| 20 | SCHMIDT | Surname correct. |
| 09, 10 | "Fumez les Cigarettes ..." | Advertising text, as printed on the card. |
| others | none, or noise | Detection was wrong, or text was small, stylised or rotated. |

The 100% name and number accuracy on synthetic cards **does not transfer**. Real cards put many text
elements in large type (team, set, slogans), and the rule-based name parser cannot tell them apart.
The editable label field exists because of this.

## Similarity search

The reference set holds the 24 synthetic designs only, so none of these real cards is in it. Any
"closest match" for a real card is meaningless. Similarity search has not been evaluated on real
cards.

## Runtime

With OCR, 6 to 48 s per image in the latest run on an Apple M3 CPU (an earlier run took 3 to 16 s;
times vary with machine load and are dominated by OCR). Without OCR, 0.2 to 0.6 s.
