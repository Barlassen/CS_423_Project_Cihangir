"""Result tables and failure galleries for the final runs of all methods.

    python scripts/error_analysis.py --runs ~/CS423/results/final

Every subdirectory of --runs with a per_frame.csv[.gz] is one run. Learned
methods have one run per seed (m3_s0, m3_s1, ...). Outputs go to
results/error_analysis/ by default:

    overall.{md,tex}                        all test sets, one row per method
    <dataset>_<group>_<metric>.{md,tex}     JI by background / condition / surface
    categories.{md,tex}, categories.json    JI per failure category
    gallery_<category>.jpg, gallery_frames.json
    frame_features.csv                      contrast / sharpness per frame (cache)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from docloc_analysis import gallery, tables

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

    if not args.no_gallery:
        if not samples:
            print("No images found, galleries skipped")
        else:
            size = (args.tile_width, round(args.tile_width * 0.75))
            gallery.write_galleries(results, categories, samples, reader, out, k=args.per_method,
                                    tile_size=size, fmt=args.format)
    return 0


if __name__ == "__main__":
    sys.exit(main())
