"""Grid search for the two M2 thresholds on the SmartDoc validation split.

    python scripts/tune_m2.py --every-nth 10 --jobs 4

For every (canny_high, hough_threshold) pair the evaluator writes its
per-frame table to OUT/runs/<config>/. The grid with one row per pair goes to
OUT/grid.csv and the chosen pair to OUT/best_params.json; both small files
are also copied to results/m2_tuning/ in this repository. All other M2
parameters keep their defaults.

Selection: highest mean JI, ties broken by the share of frames with
JI >= 0.9. Only the validation split is used here. Times in the grid come
from parallel runs and are only a rough guide; CPU timing is measured
separately.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from docloc_core.data import load
from docloc_core.evaluate import run
from docloc_hough.m2 import HoughM2

REPO = Path(__file__).resolve().parents[1]
CANNY_HIGH = [10, 15, 20, 30, 40, 50, 75, 100, 150]
HOUGH_THRESHOLD = [10, 20, 30, 40, 50, 60, 80, 100]


def config_name(canny_high, hough_threshold) -> str:
    return f"ch{canny_high:g}_ht{hough_threshold:g}"


def frame_stats(df: pd.DataFrame) -> dict:
    return {
        "n": len(df),
        "mean_ji": float(df["ji"].mean()),
        "frac_ji_ge_0.9": float((df["ji"] >= 0.9).mean()),
        "mean_corner_err": float(df["corner_err"].mean()),
        "failures": int((~df["ok"].astype(bool)).sum()),
        "median_time_ms": float(df["time_ms"].median()),
    }


def _run_one(args):
    ch, ht, samples, run_dir = args
    run(HoughM2(canny_high=ch, hough_threshold=ht), samples, run_dir, progress=False)
    return ch, ht


def tune(samples, canny_values, hough_values, out_dir, jobs=1, resume=False) -> pd.DataFrame:
    out_dir = Path(out_dir)
    configs = [(ch, ht) for ch in canny_values for ht in hough_values]
    todo = [(ch, ht, samples, out_dir / "runs" / config_name(ch, ht)) for ch, ht in configs
            if not (resume and (out_dir / "runs" / config_name(ch, ht) / "per_frame.csv").exists())]

    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for ch, ht in pool.map(_run_one, todo):
                print(f"done {config_name(ch, ht)}", flush=True)
    else:
        for item in todo:
            _run_one(item)
            print(f"done {config_name(item[0], item[1])}", flush=True)

    rows = []
    for ch, ht in configs:
        df = pd.read_csv(out_dir / "runs" / config_name(ch, ht) / "per_frame.csv")
        row = {"canny_high": ch, "hough_threshold": ht, **frame_stats(df)}
        rows.append(row)
        print(f"{config_name(ch, ht):>12}  mean JI {row['mean_ji']:.4f}  "
              f"JI>=0.9 {row['frac_ji_ge_0.9']:.3f}  failures {row['failures']}")

    grid = pd.DataFrame(rows)
    grid.to_csv(out_dir / "grid.csv", index=False, float_format="%.6g")
    return grid


def pick_best(grid: pd.DataFrame) -> dict:
    best = grid.sort_values(["mean_ji", "frac_ji_ge_0.9"], ascending=False).iloc[0]
    err = float(best["mean_corner_err"])
    return {
        "canny_high": float(best["canny_high"]),
        "hough_threshold": int(best["hough_threshold"]),
        "mean_ji": float(best["mean_ji"]),
        "frac_ji_ge_0.9": float(best["frac_ji_ge_0.9"]),
        "mean_corner_err": None if math.isnan(err) else err,
        "failures": int(best["failures"]),
        "n": int(best["n"]),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every-nth", type=int, default=10)
    ap.add_argument("--canny-high", type=float, nargs="+", default=CANNY_HIGH)
    ap.add_argument("--hough-threshold", type=int, nargs="+", default=HOUGH_THRESHOLD)
    ap.add_argument("--out", type=Path, default=Path("~/CS423/results/tune_m2").expanduser())
    ap.add_argument("--save", type=Path, default=REPO / "results" / "m2_tuning",
                    help="where to copy grid.csv and best_params.json")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--jobs", type=int, default=1, help="configurations run in parallel")
    ap.add_argument("--resume", action="store_true", help="reuse finished configurations in --out")
    args = ap.parse_args(argv)

    samples = load("smartdoc", split="val", every_nth=args.every_nth, root=args.data_root)
    if not samples:
        raise SystemExit("No SmartDoc validation frames found. Prepare the data with docloc-core first.")
    print(f"{len(samples)} validation frames, "
          f"{len(args.canny_high) * len(args.hough_threshold)} configurations")

    args.out.mkdir(parents=True, exist_ok=True)
    grid = tune(samples, args.canny_high, args.hough_threshold, args.out, jobs=args.jobs, resume=args.resume)

    best = pick_best(grid)
    best.update({"split": "smartdoc:val", "every_nth": args.every_nth, "criterion": "mean_ji"})
    with open(args.out / "best_params.json", "w") as f:
        json.dump(best, f, indent=2)
    print("best:", json.dumps(best))

    args.save.mkdir(parents=True, exist_ok=True)
    for name in ("grid.csv", "best_params.json"):
        shutil.copy(args.out / name, args.save / name)


if __name__ == "__main__":
    main()
