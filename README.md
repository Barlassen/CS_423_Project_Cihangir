# CS 423 Project: Hough method and analysis

Part of our CS 423 term project *Where Does Geometry Break? Classical vs.
Learned Document Localization for Smartphone Scanning*.

This repository contains two packages:

- `docloc_hough`: M2, a Hough-based quadrilateral search. Line segments from
  Canny edges are split into two orientation families, near-duplicate lines
  are merged, pairs from each family are combined into candidate
  quadrilaterals, and the candidates are scored by edge support, area and
  corner angles. Corners are line intersections and may lie outside the
  image. It is a simplified version of the method of Tropin et al. (2021).
- `docloc_analysis`: threshold sensitivity of the classical methods and error
  analysis (result tables, failure galleries) over the outputs of the shared
  evaluation runner.

Data loading, metrics, rectification and the evaluation runner come from
[docloc-core](https://github.com/Barlassen/CS_423_Project_Gursel). The learned
methods are in [CS_423_Project_Barlas](https://github.com/Barlassen/CS_423_Project_Barlas).

## Installation

Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

If the docloc-core repository is cloned next to this one, install it first with
`pip install -e ../CS_423_Project_Gursel` and then install this package with
`pip install -e . --no-deps` so the local copy is used.

## Data

Datasets are not stored in the repository. Set `DOCLOC_DATA` to the data folder
(default `~/CS423/data`). See the docloc-core README for download and preparation.

## Running M2

```python
import cv2
from docloc_hough.m2 import HoughM2

m2 = HoughM2()  # tuned defaults: canny_high=30, hough_threshold=50
corners = m2.predict(cv2.imread("photo.jpg"))  # (4, 2) TL, TR, BR, BL, or None
```

Evaluation on the test sets uses the runner from docloc-core:

```bash
python -m docloc_core.evaluate --method docloc_hough.m2:HoughM2 \
    --sets smartdoc:test midv500:test campus:test --out ~/CS423/results/final/m2
```

Other constructor arguments can be passed with `--kwargs '{"lines_per_group": 12}'`.

## Tuning

```bash
python scripts/tune_m2.py --every-nth 10 --jobs 4
```

Grid search over `canny_high` and `hough_threshold` on every 10th SmartDoc
validation frame. The per-frame tables go to `~/CS423/results/tune_m2/`; the
grid and the selected pair are copied to `results/m2_tuning/`. `--resume`
reuses finished configurations. The test split is not used.

## Threshold sensitivity

```bash
python scripts/sensitivity.py --method m1
python scripts/sensitivity.py --method m2
```

Each of the two main thresholds is swept while the other stays at its tuned
value, on the same validation frames as the tuning. The table and the figure
are written to `results/sensitivity/<method>_sensitivity.{csv,png}`. Use
`--param NAME=v1,v2,...` to sweep other values or parameters.

## Error analysis

```bash
python scripts/error_analysis.py --runs ~/CS423/results/final
```

`--runs` holds one directory per run with a `per_frame.csv` or
`per_frame.csv.gz` (`m1`, `m2`, and `m3_s0`, `m3_s1`, ... for the seeds of the
learned methods). The script writes to `results/error_analysis/`:

- `overall.{md,tex}` and per-group tables (SmartDoc background, MIDV-500
  condition, campus surface), with mean ± std over seeds for the learned methods
- `categories.{md,tex,json}`: mean JI per failure category (low contrast,
  clutter, hand occlusion, corners outside the frame, motion blur)
- `breakdown.{md,tex,json}`: the categories split by test set, blurred frames
  outside the other categories, and MIDV-500 frames binned by the share of the
  page area inside the image
- `prediction_shapes.{md,tex,csv}`: share of non-convex predictions and
  predicted area relative to the ground truth, per method and test set
- `feature_summary.{md,csv}`: median contrast and sharpness per background /
  condition
- `gallery_<category>.jpg`: worst frames per method, with the ground truth and
  all predictions drawn; `gallery_outside_visible.jpg` repeats the outside
  category for frames with at least half of the page in view

With `--overview PATH` the script also draws one compact figure with a row
per category (low contrast, clutter, hand, corners outside the frame with at
least half of the page in view) and a column per method; each tile is the worst
frame of that method, with the ground truth and that method's prediction
(lowest seed for the learned methods). The picked frames are written to
`gallery_overview_frames.json`. The report figure is made with

```bash
python scripts/error_analysis.py --runs ~/CS423/results/final \
    --overview docs/report/figures/gallery_overview.jpg
```

The image measurements for the categories are cached in
`frame_features.csv`. `--no-gallery` writes the tables only. The report
tables in `docs/report/tables/` are copies of these files; the per-category
galleries stay in `results/error_analysis/` and are not used in the report.

## Results

All numbers below come from files in `results/`. JI is computed in the
document frame on SmartDoc and in image coordinates on MIDV-500. Corner error
is the mean corner distance divided by the page diagonal, over frames with a
detection. Times are the `time_ms` of the evaluation run (CPU, single-threaded
OpenCV, Apple M2); the timing used in the report is a separate run over 500
SmartDoc test frames (`results/cpu_timing.md` in CS_423_Project_Barlas), where
M2 takes 14.0 ms per frame on one thread.

### Tuning (`results/m2_tuning/`)

Grid: `canny_high` in {10, 15, 20, 30, 40, 50, 75, 100, 150}, `hough_threshold`
in {10, 20, 30, 40, 50, 60, 80, 100}, on 505 validation frames. The selected
pair is `canny_high=30`, `hough_threshold=50` (mean JI 0.800, JI >= 0.9 on
66.5% of the frames, no detection in 24 frames). These are the defaults of
`HoughM2`.

### Sensitivity (`results/sensitivity/`)

| Method | Threshold | Values swept | Mean JI over the range | At the tuned value |
|---|---|---|---|---|
| M1 | `canny_high` | 10-100 | 0.195-0.804 | 0.804 |
| M1 | `close_size` | 3-31 | 0.768-0.804 | 0.804 |
| M2 | `canny_high` | 10-100 | 0.644-0.800 | 0.800 |
| M2 | `hough_threshold` | 10-150 | 0.001-0.800 | 0.800 |

M2 is flat for `canny_high` between 15 and 30 and for `hough_threshold` up to
60; above 60 the page border is often lost (0.558 at 80, 0.150 at 100). M1
breaks down at low `canny_high` (0.195 at 10, with 129 frames without a
detection).

### Test sets (`results/m2/`)

From `summary.json`; the per-frame table is `per_frame.csv.gz`.

| Set | Frames | Mean JI | JI >= 0.9 | Corner error | No detection | Median time |
|---|---|---|---|---|---|---|
| SmartDoc test | 5,055 | 0.767 | 67.3% | 0.105 | 496 | 9.3 ms |
| MIDV-500 | 3,000 | 0.690 | 53.6% | 0.143 | 210 | 26.1 ms |
| Campus | - | not run (no photos yet) | | | | |

SmartDoc by background (mean JI): 01 0.910, 02 0.880, 03 0.938, 04 0.547,
05 0.120. MIDV-500 by condition (mean JI): TS 0.805, TA 0.848, KS 0.725,
KA 0.931, HS 0.518, HA 0.858, PS 0.305, PA 0.386, CS 0.653, CA 0.870.

M2 has no learned parameters and no model file.

### Error analysis (`results/error_analysis/`)

Run on the final results of all four methods (`m1`, `m2`, three seeds each of
`m3` and `m4`). Learned methods: mean ± std over seeds. Campus is not
included because the photos have not been collected yet.

| Subset | Frames | M1 | M2 | M3 | M4 |
|---|---:|---:|---:|---:|---:|
| Low contrast, SmartDoc | 734 | 0.382 | 0.261 | 0.953 ± 0.006 | 0.864 ± 0.029 |
| Clutter (CS/CA) | 600 | 0.078 | 0.761 | 0.189 ± 0.100 | 0.189 ± 0.023 |
| Hand (HS/HA) | 600 | 0.365 | 0.688 | 0.504 ± 0.134 | 0.361 ± 0.052 |
| Corners outside the frame | 888 | 0.259 | 0.375 | 0.213 ± 0.088 | 0.102 ± 0.022 |
| MIDV-500, page fully in view | 2,385 | 0.237 | 0.806 | 0.468 ± 0.094 | 0.328 ± 0.070 |
| MIDV-500, page 50-99% in view | 524 | 0.293 | 0.280 | 0.233 ± 0.096 | 0.083 ± 0.016 |

From `breakdown.md`. On MIDV-500 the learned methods predict quadrilaterals
that are too small (median area ratio 0.39 ± 0.14 for M3 and 0.20 ± 0.03 for
M4) and 21.8 ± 8.5% of the M4 predictions are not convex, while M1 predicts
more than twice the card area in 72.0% of its detections
(`prediction_shapes.md`). On the blurred SmartDoc frames every method scores
within 0.06 of its result on the whole set, so blur is not treated as a failure
mode.

## Report

`docs/report/` holds the LaTeX sections for M2, the error analysis and the
conclusion, with their tables in `tables/` and figures in `figures/`. They use
the preamble and `references.bib` from docloc-core and refer to the results
section and tables of CS_423_Project_Barlas.
