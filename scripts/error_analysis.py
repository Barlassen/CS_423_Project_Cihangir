"""Result tables and failure galleries for the final runs of all methods.

    python scripts/error_analysis.py --runs ~/CS423/results/final

Every subdirectory of --runs with a per_frame.csv[.gz] is one run. Learned
methods have one run per seed (m3_s0, m3_s1, ...). Outputs go to
results/error_analysis/ by default:

    overall.{md,tex}                        all test sets, one row per method
    <dataset>_<group>_<metric>.{md,tex}     JI by background / condition / surface
    categories.{md,tex}, categories.json    JI per failure category
    breakdown.{md,tex}, breakdown.json      categories split by test set, blur alone,
                                            MIDV-500 by share of the page in view
    prediction_shapes.{md,tex,csv}          convexity and relative area of the predictions
    prediction_shapes_runs.csv              the same per run
    gallery_<category>.jpg, gallery_frames.json
    gallery_overview_frames.json            frames of the --overview figure
    frame_features.csv                      contrast / sharpness per frame (cache)
    feature_summary.{md,csv}                median contrast / sharpness per group
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

from docloc_analysis import gallery, tables
from docloc_analysis.tables import DATASET_TITLES

REPO = Path(__file__).resolve().parents[1]


def load_samples(datasets, root) -> dict:
    from docloc_core.data import load

    samples = {}
    for d in datasets:
        try:
            for s in load(d, root=root):
                samples[s.sample_id] = s
        except FileNotFoundError as e:
            print(f"No images for {d}: {e}")
    return samples


# Share of the page inside the image, for MIDV-500 frames.
VISIBILITY_BINS = [
    ("page fully in view", 0.99, 1.01),
    ("page 50-99% in view", 0.5, 0.99),
    ("page 1-50% in view", 0.01, 0.5),
    ("page out of view", -0.01, 0.01),
]


def breakdown_subsets(frames, categories, samples, features) -> tuple[dict, dict]:
    """Frame subsets that separate the effects mixed in the categories.

    Each category is split by test set, motion blur is also taken without the
    frames of the other categories, and MIDV-500 frames are binned by the share
    of the page that lies inside the image.
    """
    dataset_of = dict(zip(frames["sample_id"], frames["dataset"]))
    subsets = {}
    others = set().union(*(ids for c, ids in categories.items() if c != "blur"))
    named = list(categories.items())
    named.append(("blur_only", categories.get("blur", set()) - others))
    for cat, ids in named:
        label = gallery.CATEGORIES.get(cat, "Motion blur, no other category")
        for d in DATASET_TITLES:
            part = {i for i in ids if dataset_of.get(i) == d}
            if part:
                subsets[f"{label}, {DATASET_TITLES[d]}"] = part

    fractions = {}
    if features is not None and not features.empty:
        size = features.drop_duplicates("sample_id").set_index("sample_id")[["width", "height"]]
        for sid, ds in dataset_of.items():
            if ds == "midv500" and sid in samples and sid in size.index:
                w, h = size.loc[sid]
                fractions[sid] = gallery.visible_fraction(samples[sid].corners, int(w), int(h))
    for name, lo, hi in VISIBILITY_BINS:
        ids = {s for s, v in fractions.items() if lo <= v < hi}
        if ids:
            subsets[f"MIDV-500, {name}"] = ids
    return subsets, fractions


def feature_summary(frames, features, categories) -> pd.DataFrame:
    """Median contrast and sharpness per group, and how many frames of each group
    fall into the low contrast and blur categories."""
    df = frames.merge(features[["sample_id", "contrast", "sharpness"]], on="sample_id")
    df["group"] = [r.background if r.dataset == "smartdoc" else r.condition for r in df.itertuples()]
    rows = []
    for (dataset, group), part in df.groupby(["dataset", "group"]):
        ids = set(part["sample_id"])
        rows.append({"dataset": dataset, "group": group, "n": len(part),
                     "contrast_median": part["contrast"].median(),
                     "sharpness_median": part["sharpness"].median(),
                     "low_contrast_frames": len(ids & categories["low_contrast"]),
                     "blur_frames": len(ids & categories["blur"])})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default=os.path.expanduser("~/CS423/results/final"),
                    help="directory with one subdirectory per run")
    ap.add_argument("--out", default=str(REPO / "results" / "error_analysis"))
    ap.add_argument("--methods", nargs="+", default=None, help="only these methods (e.g. m1 m2 m3 m4)")
    ap.add_argument("--root", default=None, help="data root (default: $DOCLOC_DATA)")
    ap.add_argument("--per-method", type=int, default=4, help="worst frames per method in a gallery")
    ap.add_argument("--quantile", type=float, default=0.1,
                    help="share of frames per dataset counted as low contrast / blurred")
    ap.add_argument("--tile-width", type=int, default=320)
    ap.add_argument("--format", choices=["jpg", "png"], default="jpg")
    ap.add_argument("--no-gallery", action="store_true", help="tables only")
    ap.add_argument("--overview", default=None, metavar="PATH",
                    help="also write one compact figure to PATH: a row per category, a column per "
                         "method, each tile the worst frame of that method")
    ap.add_argument("--overview-tile-width", type=int, default=540)
    ap.add_argument("--no-features", action="store_true",
                    help="skip the image measurements (contrast, sharpness, GT outside the image)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    results = tables.load_results(args.runs, args.methods)
    runs = sorted(results["run"].unique())
    print(f"Runs: {', '.join(runs)}")
    for w in tables.check_same_frames(results):
        print(f"Warning: {w}")

    for path in tables.write_tables(results, out):
        print(f"Wrote {path}")

    frames = results.drop_duplicates("sample_id")[["sample_id", "dataset", "background", "condition"]]
    needs_images = not (args.no_features and args.no_gallery)
    samples = load_samples(sorted(frames["dataset"].unique()), args.root) if needs_images else {}
    reader = None
    if samples:
        from docloc_core.data import read_image as reader

    features = None
    if not args.no_features and samples:
        todo = [samples[s] for s in frames["sample_id"] if s in samples]
        features = gallery.compute_features(todo, reader, cache_path=out / "frame_features.csv")

    categories, thresholds = gallery.assign_categories(frames, features, args.quantile)
    if args.no_features:
        print("Image measurements skipped: low contrast is background05 only, no blur category")
    with open(out / "categories.json", "w") as f:
        json.dump({
            "quantile": args.quantile,
            "thresholds": thresholds,
            "counts": {c: len(ids) for c, ids in categories.items()},
            "runs": runs,
        }, f, indent=2)

    named = {gallery.CATEGORIES[c]: ids for c, ids in categories.items() if ids}
    table = tables.subset_table(
        results, named, caption=r"Mean $\JI$ in each failure category. $\JI$ is measured in the "
        r"document frame on SmartDoc and in the image elsewhere. A frame can be in several categories.",
        label="tab:categories")
    if table:
        for text, ext in zip(table, ("md", "tex")):
            (out / f"categories.{ext}").write_text(text)
        print(f"Wrote {out / 'categories.md'}")

    if features is not None and not features.empty:
        summary = feature_summary(frames, features, categories)
        summary.to_csv(out / "feature_summary.csv", index=False, float_format="%.4g")
        cols = list(summary.columns)
        (out / "feature_summary.md").write_text(tables.to_markdown(
            cols, [[f"{v:.4g}" if isinstance(v, float) else str(v) for v in r] for r in summary.itertuples(index=False)]))

    subsets, fractions = breakdown_subsets(frames, categories, samples, features)
    table = tables.subset_table(
        results, subsets, caption=r"Mean $\JI$ of the failure categories split by test set, motion "
        r"blur without the frames of the other categories, and MIDV-500 frames by the share of the "
        r"page area inside the image.", label="tab:breakdown", wide=True)
    if table:
        for text, ext in zip(table, ("md", "tex")):
            (out / f"breakdown.{ext}").write_text(text)
        print(f"Wrote {out / 'breakdown.md'}")
    with open(out / "breakdown.json", "w") as f:
        json.dump({
            "counts": {name: len(ids) for name, ids in subsets.items()},
            "midv500_visible_fraction_mean": (sum(fractions.values()) / len(fractions)) if fractions else None,
        }, f, indent=2)

    if samples:
        shapes = tables.shape_stats(results, {sid: s.corners for sid, s in samples.items()})
        shapes.to_csv(out / "prediction_shapes_runs.csv", index=False, float_format="%.6g")
        md, tex, agg = tables.shape_table(shapes)
        (out / "prediction_shapes.md").write_text(md)
        (out / "prediction_shapes.tex").write_text(tex)
        agg.to_csv(out / "prediction_shapes.csv", index=False, float_format="%.6g")
        print(f"Wrote {out / 'prediction_shapes.md'}")

    if not args.no_gallery:
        if not samples:
            print("No images found, galleries skipped")
        else:
            size = (args.tile_width, round(args.tile_width * 0.75))
            # Frames without a visible page score 0 for every method and fill the
            # outside gallery, so it is also drawn for frames with most of the page in view.
            shown = dict(categories)
            shown["outside_visible"] = {s for s in categories["outside"] if fractions.get(s, 0.0) >= 0.5}
            titles = {"outside_visible": "Corners outside the frame, at least half of the page in view"}
            gallery.write_galleries(results, shown, samples, reader, out, k=args.per_method,
                                    tile_size=size, fmt=args.format, titles=titles)
            if args.overview:
                tile = (args.overview_tile_width, round(args.overview_tile_width * 245 / 540))
                picked = gallery.write_overview(results, shown, samples, reader, args.overview,
                                                tile_size=tile)
                with open(out / "gallery_overview_frames.json", "w") as f:
                    json.dump(picked, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
