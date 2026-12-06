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
- `gallery_<category>.jpg`: worst frames per method, with the ground truth and
  all predictions drawn

The image measurements for the categories are cached in
`frame_features.csv`. `--no-gallery` writes the tables only. The final error
analysis is run once the learned methods are evaluated.

## Results

All numbers below come from files in `results/`. JI is computed in the
document frame on SmartDoc and in image coordinates on MIDV-500. Corner error
is the mean corner distance divided by the page diagonal, over frames with a
detection. Times are CPU, single-threaded OpenCV, Apple M2.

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

## Report

`docs/report/` holds the LaTeX sections for M2, the error analysis and the
conclusion. They use the preamble and `references.bib` from docloc-core.
