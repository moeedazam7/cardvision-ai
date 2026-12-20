# Research roadmap

The MVP shows what classical computer vision can measure reliably (geometry, centring) and where it can't (surface defects on busy artwork). The roadmap moves the uncertain parts to learned models, but only once there is labelled data to train and, more importantly, to validate them. The ordering follows that dependency.

## Phase 1: data foundations (months 0-6)

**Capture protocol.** A fixed imaging rig: diffuse and raking light, a known background, a calibration target in frame, and a fixed resolution of at least 600 dpi equivalent. Most of the detection failures recorded in `EVALUATION.md` come from uncontrolled capture (low border/background contrast, lighting gradients). Controlling capture removes them before any modelling.

**Annotation schema.** Define it with graders, not for them.
- Defect classes: corner wear (blunting, whitening, delamination), edge whitening, chipping, surface scratch, print line, indentation, crease, staining.
- Geometry: polygon masks, side, and severity on a short ordinal scale.
- Per-card fields: centring measurements as currently produced, the final grade, and grader ID.

**Annotation tooling.** Extend the human review panel already in this app. Every accepted, rejected or corrected candidate is a labelled example, and missed defects entered by reviewers become hard positives. This lets the review workflow produce training data as a by-product.

**Inter-grader agreement study.** Have several graders review the same cards blind. Cohen's/Fleiss' kappa per defect class sets the ceiling any model can reasonably reach. A model that agrees with graders as often as they agree with each other is "good enough".

**Dataset governance.** Version the data with DVC or similar. Split train/validation/test by card, never by image. Hold out a frozen test set that is never used for tuning.

## Phase 2: supervised defect detection (months 6-15)

**Baselines first.** Report the current classical detectors on the real annotated test set. This is the number every learned model must beat.

**Detection and segmentation.**
- Defect localisation: fine-tune a pretrained detector or segmenter (e.g. a YOLO-family detector, or a U-Net or Mask R-CNN style segmenter) on corner, edge and surface crops.
- Corners and edges: these are small, fixed-location regions, so a lightweight crop classifier per corner and edge strip is likely to beat full-image detection.

**Reference-difference surface inspection.** For cards with a clean reference scan (found via the similarity search), register the query to the reference with a homography plus a local refinement such as ECC. Then classify the residual. This separates artwork from damage, which is the main failure of the current top-hat approach.

**Calibration and uncertainty.**
- Calibrate scores with temperature scaling, so that "0.8" means 80% on held-out data.
- Add abstention: low-confidence cases are routed to a human, consistent with the human-in-the-loop design.

**Metrics.**
- Per-class precision/recall and PR-AUC at the operating points graders care about.
- Localisation IoU.
- Centring error in mm against calliper measurements of physical cards.

## Phase 3: model fine-tuning and retrieval (months 12-24)

**Domain-adapted embeddings.** Fine-tune CLIP or DINOv2 embeddings contrastively on card scans, with positives being the same card under different captures. This would sharpen retrieval margins; frozen CLIP's median top-1/top-2 margin is small on similar templates (see `EVALUATION.md`).

**OCR.** Fine-tune the recogniser on card typography, and add set-symbol recognition and checklist lookups so the extracted metadata can be validated against a known set list.

**Grade-related modelling (carefully).** Model how measured attributes relate to grader decisions, and analyse disagreements. Present any grade estimate as an aid with uncertainty and abstention, never as a replacement for the grader.

**Authentication is a separate research question.** It needs microscopy-level print features (rosette patterns, ink spectra, card-stock texture) and adversarial evaluation. Visual similarity is not evidence of authenticity.

## Phase 4: MLOps and deployment (continuous from month 9)

- **Experiment tracking:** MLflow or Weights & Biases, with dataset hashes logged per run.
- **Model registry and promotion:** promote a model only when it beats the current one on the frozen test set and passes per-class regression gates. Shadow-deploy new models alongside the current one before switching.
- **Monitoring:**
  - input drift (brightness, sharpness, background statistics);
  - outcome drift (reviewer accept/reject rates per candidate type);
  - a rising rejection rate is an early warning that a detector has degraded.
- **Feedback loop:** reviewer decisions flow back into the labelled pool. Schedule retraining, with human sign-off on each promotion.
- **Reproducibility and audit:** every inspection record stores software and model versions, which the SQLite schema here already records. This keeps any reported finding traceable to the model that produced it.
- **Inference:** export to ONNX and quantise for CPU throughput on the grading floor. Track latency budgets per stage, as the dashboard already does.

## Research questions suitable for KTP/academic output

1. How much does controlled raking-light capture improve classical versus learned surface-defect detection?
2. Can reference-difference inspection with learned registration close the gap on busy artwork?
3. How well do model confidences agree with inter-grader agreement, and can abstention match human consistency?
4. What is the minimum annotated set size per defect class for useful recall, using active learning from reviewer feedback?
