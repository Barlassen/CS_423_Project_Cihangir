import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from docloc_core.api import Sample

from docloc_analysis import gallery, tables

REPO = Path(__file__).resolve().parents[1]
COLUMNS = ["sample_id", "dataset", "split", "background", "doc_type", "condition", "surface",
           "ji", "corner_err", "time_ms", "ok", "px0", "py0", "px1", "py1", "px2", "py2", "px3", "py3"]
GT = np.array([[60, 40], [260, 40], [260, 200], [60, 200]], np.float32)


def frame_list():
    frames = []
    for bg in ("background01", "background05"):
        for i in range(3):
            frames.append((f"{bg}_letter005_{i + 1:04d}", "smartdoc", bg, ""))
    for cond in ("TS", "HA", "PS", "CA"):
        for i in range(2):
            frames.append((f"01_alb_id_{cond}01_{i + 1:02d}", "midv500", "", cond))
    return frames


def write_run(final_dir, name, ji_of, offset=0.0):
    rows = []
    for sid, dataset, bg, cond in frame_list():
        ji = ji_of(sid)
        ok = ji > 0
        p = GT + offset if ok else np.full((4, 2), np.nan)
        rows.append([sid, dataset, "test", bg, "letter" if dataset == "smartdoc" else "01_alb_id", cond, "",
                     ji, 0.1 if ok else np.nan, 5.0, ok, *p.reshape(-1)])
    d = final_dir / name
    d.mkdir(parents=True)
    path = d / ("per_frame.csv.gz" if name.endswith("s1") else "per_frame.csv")
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)


@pytest.fixture
def final_dir(tmp_path):
    root = tmp_path / "final"
    # m1 fails on background05 and on clutter, m3 is near perfect with two seeds
    write_run(root, "m1", lambda s: 0.0 if ("background05" in s or "CA" in s) else 0.8)
    write_run(root, "m3_s0", lambda s: 0.9, offset=2.0)
    write_run(root, "m3_s1", lambda s: 1.0, offset=1.0)
    return root


def test_split_run_name():
    assert tables.split_run_name("m3_s0") == ("m3", 0)
    assert tables.split_run_name("m4_s12") == ("m4", 12)
    assert tables.split_run_name("m1") == ("m1", None)
    assert tables.method_label("m2") == "M2"


def test_load_and_group_stats(final_dir):
    results = tables.load_results(final_dir)
    assert sorted(results["run"].unique()) == ["m1", "m3_s0", "m3_s1"]
    assert tables.check_same_frames(results) == []

    agg = tables.aggregate_seeds(tables.run_stats(results))
    row = agg[(agg.method == "m3") & (agg.dataset == "smartdoc") & (agg.group == "All")].iloc[0]
    assert row["n"] == 6 and row["n_runs"] == 2
    assert row["mean_ji"] == pytest.approx(0.95)
    assert row["mean_ji_std"] == pytest.approx(np.std([0.9, 1.0], ddof=1))
    assert row["frac_ji_ge_0.9"] == pytest.approx(1.0)

    m1 = agg[(agg.method == "m1") & (agg.dataset == "smartdoc")].set_index("group")
    assert m1.loc["background05", "mean_ji"] == 0.0
    assert m1.loc["background01", "mean_ji"] == pytest.approx(0.8)
    assert m1.loc["All", "mean_ji"] == pytest.approx(0.4)
    assert math.isnan(m1.loc["All", "mean_ji_std"])
    # frames without detection have no corner error
    assert m1.loc["background05", "failures"] == 3
    assert math.isnan(m1.loc["background05", "mean_corner_err"])


def test_group_table_order_and_format(final_dir):
    agg = tables.aggregate_seeds(tables.run_stats(tables.load_results(final_dir)))
    t = tables.group_table(agg, "midv500", "mean_ji")
    assert t["groups"] == ["TS", "HA", "PS", "CA", "All"]
    md, tex = tables.render_group_table(t, agg)
    assert "| CA | 2 | 0.000 | **0.950 ± 0.071** |" in md
    assert r"\toprule" in tex and r"\bottomrule" in tex
    assert r"$0.950 \pm 0.071$" in tex
    assert tables.group_table(agg, "campus") is None


def test_format_value():
    assert tables.format_value(0.75, math.nan, "frac_ji_ge_0.9") == "75.0"
    assert tables.format_value(math.nan, math.nan, "mean_ji") == "-"
    assert tables.format_value(0.5, 0.01, "mean_ji", latex=True) == r"$0.500 \pm 0.010$"


def test_write_tables(final_dir, tmp_path):
    out = tmp_path / "out"
    written = {p.name for p in tables.write_tables(tables.load_results(final_dir), out)}
    assert {"overall.md", "overall.tex", "group_stats.csv", "smartdoc_background_mean_ji.tex",
            "midv500_condition_frac_ji_ge_09.md"} <= written
    assert not any(n.startswith("campus") for n in written)
    overall = (out / "overall.tex").read_text()
    assert r"\begin{table*}" in overall and "M1" in overall and "M3" in overall


def test_mismatched_frames_are_reported(final_dir):
    results = tables.load_results(final_dir)
    results = results[~((results["run"] == "m1") & (results["sample_id"] == "01_alb_id_TS01_01"))]
    warnings = tables.check_same_frames(results)
    assert len(warnings) == 1 and warnings[0].startswith("m1")


def test_per_frame_by_method_uses_lowest_seed(final_dir):
    frames = tables.per_frame_by_method(tables.load_results(final_dir))
    r = frames[(frames.method == "m3") & (frames.sample_id == "01_alb_id_CA01_01")].iloc[0]
    assert r["ji"] == pytest.approx(0.95)
    assert r["shown_run"] == "m3_s0" and r["ji_shown"] == pytest.approx(0.9)
    assert r["px0"] == pytest.approx(GT[0, 0] + 2.0)


def test_frame_features():
    image = np.full((240, 320, 3), 200, np.uint8)
    cv2.fillPoly(image, [GT.astype(np.int32)], (230, 230, 230))
    f = gallery.frame_features(image, GT)
    assert f["contrast"] == pytest.approx(30 / 255, abs=0.02)
    assert not f["gt_outside"]

    sharp = image.copy()
    sharp[60:180:6, 80:240] = 0  # text-like lines on the page
    blurred = cv2.GaussianBlur(sharp, (0, 0), 3)
    assert gallery.frame_features(blurred, GT)["sharpness"] < gallery.frame_features(sharp, GT)["sharpness"]

    outside = GT.copy()
    outside[1, 0] = 400
    assert gallery.frame_features(image, outside)["gt_outside"]
    outside[1, 0] = 320  # on the border, within the tolerance
    assert not gallery.frame_features(image, outside)["gt_outside"]


def test_visible_fraction():
    assert gallery.visible_fraction(GT, 320, 240) == pytest.approx(1.0)
    assert gallery.visible_fraction(GT + [160, 0], 320, 240) == pytest.approx(0.5)
    assert gallery.visible_fraction(GT + [400, 0], 320, 240) == 0.0
    assert gallery.visible_fraction(GT[::-1].copy(), 320, 240) == pytest.approx(1.0)


def test_assign_categories():
    frames = pd.DataFrame(frame_list(), columns=["sample_id", "dataset", "background", "condition"])
    features = pd.DataFrame({
        "sample_id": frames["sample_id"],
        "dataset": frames["dataset"],
        "gt_outside": [False] * len(frames),
        "contrast": np.linspace(0.1, 0.9, len(frames)),
        "sharpness": np.linspace(100, 10, len(frames)),
    })
    features.loc[0, "gt_outside"] = True
    cats, thresholds = gallery.assign_categories(frames, features, quantile=0.2)

    assert cats["clutter"] == {"01_alb_id_CA01_01", "01_alb_id_CA01_02"}
    assert cats["hand"] == {"01_alb_id_HA01_01", "01_alb_id_HA01_02"}
    assert {"01_alb_id_PS01_01", "background01_letter005_0001"} <= cats["outside"]
    assert {f"background05_letter005_{i:04d}" for i in (1, 2, 3)} <= cats["low_contrast"]
    assert "background01_letter005_0001" in cats["low_contrast"]  # lowest contrast in SmartDoc
    assert "01_alb_id_CA01_02" in cats["blur"]  # lowest sharpness in MIDV-500
    assert set(thresholds) == {"smartdoc:contrast", "smartdoc:sharpness", "midv500:contrast",
                               "midv500:sharpness"}

    cats, thresholds = gallery.assign_categories(frames, None)
    assert cats["blur"] == set() and thresholds == {}
    assert len(cats["low_contrast"]) == 3


def test_worst_frames_spreads_over_clips_and_documents():
    frames = pd.DataFrame({
        "sample_id": ["a_clip1_01", "a_clip1_02", "a_clip2_01", "b_clip1_01", "b_clip1_02"],
        "dataset": ["midv500"] * 5,
        "doc_type": ["a", "a", "a", "b", "b"],
        "ji": [0.0, 0.0, 0.5, 0.0, 0.9],
        "corner_err": [np.nan, 0.8, 0.3, 0.2, 0.01],
    })
    ids = set(frames["sample_id"])
    # wrong detection with the largest error first, then another document
    assert gallery.worst_frames(frames, ids, 2) == ["a_clip1_02", "b_clip1_01"]
    # then a new clip of a document already used, then the remaining frames
    assert gallery.worst_frames(frames, ids, 4) == ["a_clip1_02", "b_clip1_01", "a_clip2_01", "a_clip1_01"]


def test_draw_tile_keeps_outside_corners_visible():
    image = np.full((100, 200, 3), 255, np.uint8)
    gt = np.array([[-50, 10], [150, 10], [150, 90], [-50, 90]], np.float32)
    tile = gallery.draw_tile(image, gt, {"m1": None}, {"m1": (0, 0, 255)}, size=(250, 100))
    assert tile.shape == (100, 250, 3)
    green = (tile[:, :, 1] > 150) & (tile[:, :, 0] < 100) & (tile[:, :, 2] < 100)
    # the left edge of the GT lies left of the image, on the grey padding
    assert green[:, :30].any()


def test_save_compact(tmp_path):
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (900, 1400, 3), dtype=np.uint8)
    path = gallery.save_compact(tmp_path / "g.jpg", noise, max_bytes=300_000)
    assert path.stat().st_size <= 300_000
    assert cv2.imread(str(path)) is not None


def test_galleries_from_synthetic_images(final_dir, tmp_path):
    results = tables.load_results(final_dir)
    image = np.full((240, 320, 3), 90, np.uint8)
    cv2.fillPoly(image, [GT.astype(np.int32)], (240, 240, 240))
    samples = {sid: Sample(sid, ds, "test", "", GT) for sid, ds, _, _ in frame_list()}
    frames = results.drop_duplicates("sample_id")[["sample_id", "dataset", "background", "condition"]]
    cats, _ = gallery.assign_categories(frames)

    out = tmp_path / "gal"
    picked = gallery.write_galleries(results, cats, samples, lambda s: image, out, k=2)
    assert (out / "gallery_clutter.jpg").stat().st_size < 1_000_000
    assert not (out / "gallery_blur.jpg").exists()
    clutter_m1 = [p["sample_id"] for p in picked["clutter"]["m1"]]
    assert clutter_m1 == ["01_alb_id_CA01_01", "01_alb_id_CA01_02"]
    saved = json.loads((out / "gallery_frames.json").read_text())
    assert saved["clutter"]["m3"][0]["shown_run"] == "m3_s0"


def test_focus_window_has_tile_aspect_and_covers_quads():
    gt = np.array([[100, 300], [300, 300], [300, 700], [100, 700]], float)
    x0, y0, x1, y1 = gallery.focus_window([gt, None], 1080, 1920, aspect=2.0)
    assert (x1 - x0) / (y1 - y0) == pytest.approx(2.0)
    assert x0 <= 100 and x1 >= 300 and y0 <= 300 and y1 >= 700
    # a corner far outside the image is cut at the padding limit
    far = gt + [[0, 0], [5000, 0], [0, 0], [0, 0]]
    x0, _, x1, _ = gallery.focus_window([far], 1080, 1920, aspect=2.0, max_pad=0.5)
    assert x1 < 2.0 * 1080


def test_overview_one_tile_per_category_and_method(final_dir, tmp_path):
    results = tables.load_results(final_dir)
    image = np.full((240, 320, 3), 90, np.uint8)
    cv2.fillPoly(image, [GT.astype(np.int32)], (240, 240, 240))
    samples = {sid: Sample(sid, ds, "test", "", GT) for sid, ds, _, _ in frame_list()}
    frames = results.drop_duplicates("sample_id")[["sample_id", "dataset", "background", "condition"]]
    cats, _ = gallery.assign_categories(frames)

    path = tmp_path / "overview.jpg"
    picked = gallery.write_overview(results, cats, samples, lambda s: image, path,
                                    rows={"low_contrast": "Low contrast", "clutter": "Clutter"},
                                    tile_size=(270, 122), gap=4)
    figure = cv2.imread(str(path))
    assert figure is not None and path.stat().st_size < 1_000_000
    # label column + 2 methods, header + 2 rows
    assert figure.shape[1] == 24 + 2 * (4 + 270)
    assert figure.shape[0] == 22 + 2 * (4 + 122)
    # same first pick as the per-category gallery
    assert picked["clutter"]["m1"]["sample_id"] == "01_alb_id_CA01_01"
    assert picked["clutter"]["m3"]["shown_run"] == "m3_s0"
    assert gallery.short_id("background05_letter005_0038", "smartdoc") == "bg05"
    assert gallery.short_id("21_esp_id_old_PA21_03", "midv500") == "PA21"


def test_script_tables_only(final_dir, tmp_path):
    out = tmp_path / "ea"
    proc = subprocess.run([sys.executable, str(REPO / "scripts" / "error_analysis.py"), "--runs", str(final_dir),
                           "--out", str(out), "--no-gallery", "--no-features"],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert (out / "overall.md").exists() and (out / "categories.tex").exists()
    counts = json.loads((out / "categories.json").read_text())["counts"]
    assert counts["clutter"] == 2 and counts["blur"] == 0
    breakdown = json.loads((out / "breakdown.json").read_text())["counts"]
    assert breakdown["Low page-background contrast, SmartDoc"] == 3
