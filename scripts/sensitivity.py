"""Threshold sensitivity of M1 and M2 on the SmartDoc validation split.

    python scripts/sensitivity.py --method m1
    python scripts/sensitivity.py --method m2
    python scripts/sensitivity.py --method m2 --param canny_high --param hough_threshold=20,40,60,80

Each of the two main thresholds is swept around its tuned default (the
constructor default) while the other one stays fixed. --param NAME uses a
range of multiples of the default; --param NAME=v1,v2,... gives the values.
Explicit --param options replace the preset for that method.

Per-frame tables go to OUT/<method>/runs/. The summary table
<method>_sensitivity.csv and the figure <method>_sensitivity.png are written
to OUT and copied to results/sensitivity/ in this repository.
"""
from __future__ import annotations

import argparse
import importlib
import json
import shutil
from pathlib import Path

from docloc_core.data import load
from docloc_analysis.sensitivity import build_grid, parse_param, plot_sensitivity, sweep

REPO = Path(__file__).resolve().parents[1]

# Presets: class and the two thresholds with their sweep values (None = range
# around the default). The values bracket the tuned pairs, (30, 19) for M1 and
# (30, 50) for M2.
PRESETS = {
    "m1": ("docloc_core.methods.m1_contour:ContourM1", {
        "canny_high": [10, 15, 20, 25, 30, 40, 50, 75, 100],
        "close_size": [3, 7, 11, 15, 17, 19, 21, 25, 31],
    }),
    "m2": ("docloc_hough.m2:HoughM2", {
        "canny_high": [10, 15, 20, 25, 30, 40, 50, 75, 100],
        "hough_threshold": [10, 20, 30, 40, 50, 60, 80, 100, 150],
    }),
}


def load_class(spec: str):
    module_name, _, class_name = spec.partition(":")
    if not class_name:
        raise SystemExit(f"--method must be m1, m2 or MODULE:CLASS, got {spec!r}")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        raise SystemExit(f"cannot import {module_name}: {e}")
    return getattr(module, class_name)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, help="m1, m2 or MODULE:CLASS")
    ap.add_argument("--label", default=None, help="name used for output files (default: m1/m2/class name)")
    ap.add_argument("--param", action="append", default=[], metavar="NAME[=V1,V2,...]",
                    help="threshold to sweep; repeat for each one")
    ap.add_argument("--kwargs", default="{}", help="JSON dict of fixed constructor arguments")
    ap.add_argument("--every-nth", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("~/CS423/results/sensitivity").expanduser())
    ap.add_argument("--save", type=Path, default=REPO / "results" / "sensitivity",
                    help="where to copy the summary CSV and the figure")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--resume", action="store_true", help="reuse finished runs in --out")
    args = ap.parse_args(argv)

    if args.method in PRESETS:
        spec, params = PRESETS[args.method]
        label = args.label or args.method
    else:
        spec, params = args.method, {}
        label = args.label or args.method.partition(":")[2].lower()
    if args.param:
        params = dict(parse_param(p) for p in args.param)
    if not params:
        raise SystemExit("no parameters to sweep; pass --param NAME[=values]")

    cls = load_class(spec)
    try:
        base, grid = build_grid(cls, params, json.loads(args.kwargs))
    except ValueError as e:
        raise SystemExit(f"{e}\nPass the right names with --param.")

    samples = load("smartdoc", split="val", every_nth=args.every_nth, root=args.data_root)
    if not samples:
        raise SystemExit("No SmartDoc validation frames found. Run prepare_smartdoc.py in docloc_core first.")
    n_runs = sum(len(v) for v in grid.values()) - len(grid) + 1
    print(f"{label}: {len(samples)} validation frames, {n_runs} configurations")
    for name, values in grid.items():
        print(f"  {name}: {values} (default {base[name]})")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    table = sweep(cls, grid, samples, out / label, base=base, label=label, resume=args.resume)
    table.to_csv(out / f"{label}_sensitivity.csv", index=False, float_format="%.6g")
    title = f"{label.upper()} sensitivity, SmartDoc val (every {args.every_nth}th frame, n={len(samples)})"
    plot_sensitivity(table, out / f"{label}_sensitivity.png", title=title)

    args.save.mkdir(parents=True, exist_ok=True)
    for name in (f"{label}_sensitivity.csv", f"{label}_sensitivity.png"):
        shutil.copy(out / name, args.save / name)
    print(f"Wrote {args.save / (label + '_sensitivity.csv')} and the figure next to it")


if __name__ == "__main__":
    main()
