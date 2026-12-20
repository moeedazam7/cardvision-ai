# 90-second demonstration script

Setup: app running (`streamlit run app.py`), sample **05 multi defect** pre-selected and analysed once so the models are warm. For the 0:10 beat, have the **Real photo (CC)** source on `real_17` open in a second tab.

| Time | Screen | Say |
|---|---|---|
| 0:00 to 0:10 | Detection tab | "CardVision is an inspection assistant for graders. It measures and flags; the grader decides. This is a phone-style photo: rotated, in perspective, on a wooden surface." |
| 0:10 to 0:25 | Detection: outline and corrected card | "OpenCV segments the card two ways, background modelling and edges, then fits a line to each side so the rounded corners don't bias the corners. Across 200 synthetic photos with known geometry, median corner error is about one pixel. On real photos it's weaker: here's a real Commons photo with several cards, and it flags that it can't tell which card I mean. I can enter the corners by hand." |
| 0:25 to 0:40 | Centring tab | "On the corrected card, scanlines find the inner artwork border on each side, with sub-pixel interpolation. These are the left/right and top/bottom ratios, with a per-side confidence. On full-art cards it refuses to measure rather than inventing a border. I can override the widths if I disagree." |
| 0:40 to 0:55 | Defects tab, zoom on candidates | "These are candidates, not verdicts: corner wear and edge whitening found by colour analysis against the border, and a scratch found by a morphological top-hat filter. Each has magnified evidence and the limitations are stated. For example, scratch recall on light artwork is weak, and I report that number." |
| 0:55 to 1:05 | Metadata, then Similarity | "EasyOCR, pretrained, drafts the name and number with confidences, and I can edit the label. Frozen CLIP embeddings retrieve the closest reference design. That's identification, not authentication." |
| 1:05 to 1:25 | Review & report | "Now the human part. I accept the corner wear, reject a false candidate, and correct another. I add a defect the system missed, enter my grade and save. The SQLite record keeps machine output and my decisions separate." |
| 1:25 to 1:30 | Download PDF | "And this is the exportable inspection report, with the measurements, every decision and the disclaimer. All measured, nothing claimed that wasn't tested." |
