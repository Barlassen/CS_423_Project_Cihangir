# CS 423 Project: Hough method and analysis

Part of our CS 423 term project *Where Does Geometry Break? Classical vs.
Learned Document Localization for Smartphone Scanning*.

This repository contains two packages:

- `docloc_hough`: M2, a Hough-based quadrilateral search. Line segments from
  Canny edges are grouped into roughly horizontal and roughly vertical families,
  pairs from each family are combined into candidate quadrilaterals, and the
  candidates are scored by edge support, convexity and area. It is a simplified
  version of the method of Tropin et al. (2021).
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

## Status

Work in progress. Usage and results will be added as the method and the
analysis scripts are finished.
