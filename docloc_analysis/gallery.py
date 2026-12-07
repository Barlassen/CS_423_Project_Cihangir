"""Failure categories and failure galleries.

A frame can belong to several categories. Two of them need measurements on the
image itself (page-background contrast and sharpness), which are computed once
per frame and cached in a small CSV.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .tables import method_label, per_frame_by_method

CATEGORIES = {
    "low_contrast": "Low page-background contrast",
    "clutter": "Cluttered background",
    "hand": "Hand occlusion",
    "outside": "Corners outside the frame",
    "blur": "Motion blur",
}

GT_COLOR = (0, 200, 0)
# BGR, chosen to stay distinguishable from the green ground truth.
METHOD_COLORS = [(40, 40, 230), (230, 120, 20), (200, 40, 200), (0, 200, 255), (160, 160, 160)]
BACKGROUND = (110, 110, 110)
FONT = cv2.FONT_HERSHEY_SIMPLEX

FEATURE_SIDE = 640  # images are downscaled to this long side before measuring
OUTSIDE_TOLERANCE = 0.01  # fraction of the long image side


def _scaled_gray(image: np.ndarray, side: int = FEATURE_SIDE) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    s = min(1.0, side / max(h, w))
    if s < 1.0:
        image = cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), s


def frame_features(image: np.ndarray, gt: np.ndarray) -> dict:
    """Contrast between page and background, sharpness of the page, GT inside the image.

    contrast: absolute difference of the mean gray level in a thin band just
    inside the page border and a band of the same width just outside, in [0, 1].
    sharpness: variance of the Laplacian over the page interior (border excluded),
    a common focus measure; motion blur lowers it.
    """
    h, w = image.shape[:2]
    gt = np.asarray(gt, dtype=np.float64).reshape(4, 2)
    # A small tolerance so that corners annotated on the image border do not count.
    tol = OUTSIDE_TOLERANCE * max(w, h)
    outside = bool(np.any(gt[:, 0] < -tol) or np.any(gt[:, 1] < -tol) or np.any(gt[:, 0] > w - 1 + tol)
                   or np.any(gt[:, 1] > h - 1 + tol))

    gray, s = _scaled_gray(image)
    quad = gt * s
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 1)

    diag = 0.5 * (np.linalg.norm(quad[2] - quad[0]) + np.linalg.norm(quad[3] - quad[1]))
    band = max(3, int(round(0.04 * diag)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    inner = mask.astype(bool) & ~cv2.erode(mask, kernel).astype(bool)
    outer = cv2.dilate(mask, kernel).astype(bool) & ~mask.astype(bool)
    interior = cv2.erode(mask, kernel).astype(bool)

    contrast = math.nan
    if inner.any() and outer.any():
        contrast = abs(float(gray[inner].mean()) - float(gray[outer].mean())) / 255.0
    sharpness = math.nan
    if interior.sum() > 100:
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        sharpness = float(lap[interior].var())
    return {"width": w, "height": h, "gt_outside": outside, "contrast": contrast, "sharpness": sharpness}


def visible_fraction(gt: np.ndarray, width: int, height: int) -> float:
    """Share of the ground-truth page area that lies inside the image."""
    gt = np.asarray(gt, dtype=np.float32).reshape(4, 2)
    area = abs(cv2.contourArea(gt))
    if area <= 0:
        return math.nan
    rect = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    inter, _ = cv2.intersectConvexConvex(gt, rect)
    return float(min(1.0, max(0.0, inter) / area))


def compute_features(samples, reader, cache_path=None, progress: bool = True) -> pd.DataFrame:
    """Features for every sample, reusing rows already stored in `cache_path`."""
    cached = pd.DataFrame()
    if cache_path is not None and Path(cache_path).exists():
        cached = pd.read_csv(cache_path, dtype={"sample_id": str})
    done = set(cached["sample_id"]) if not cached.empty else set()

    rows = []
    todo = [s for s in samples if s.sample_id not in done]
    for s in tqdm(todo, desc="features", disable=not progress or not todo):
        try:
            image = reader(s)
        except FileNotFoundError as e:
            print(f"Skipping {s.sample_id}: {e}")
            continue
        rows.append({"sample_id": s.sample_id, "dataset": s.dataset, **frame_features(image, s.corners)})

    features = pd.concat([cached, pd.DataFrame(rows)], ignore_index=True)
    if cache_path is not None and rows:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(cache_path, index=False, float_format="%.6g")
    if not features.empty:
        features["gt_outside"] = features["gt_outside"].astype(str).str.lower().isin(["true", "1"])
    return features


def assign_categories(frames: pd.DataFrame, features: pd.DataFrame | None = None,
                      quantile: float = 0.1) -> tuple[dict[str, set], dict]:
    """Map each category to the set of sample_ids in it.

    `frames` needs sample_id, dataset, background and condition (one row per
    frame). "Low" contrast and sharpness mean the lowest `quantile` of the frames
    of the same dataset, because the absolute values depend on the resolution
    and the content of each dataset. Returns the sets and the thresholds used.
    """
    frames = frames.drop_duplicates("sample_id").set_index("sample_id")
    cats = {name: set() for name in CATEGORIES}
    thresholds = {}

    bg05 = (frames["dataset"] == "smartdoc") & (frames["background"] == "background05")
    cats["low_contrast"] |= set(frames.index[bg05])
    cond = frames["condition"].fillna("")
    midv = frames["dataset"] == "midv500"
    cats["clutter"] |= set(frames.index[midv & cond.isin(["CA", "CS"])])
    cats["hand"] |= set(frames.index[midv & cond.isin(["HA", "HS"])])
    cats["outside"] |= set(frames.index[midv & cond.isin(["PA", "PS"])])

    if features is not None and not features.empty:
        f = features.drop_duplicates("sample_id").set_index("sample_id")
        f = f[f.index.isin(frames.index)]
        cats["outside"] |= set(f.index[f["gt_outside"]])
        for dataset, part in f.groupby("dataset"):
            for column, cat in (("contrast", "low_contrast"), ("sharpness", "blur")):
                values = part[column].dropna()
                if values.empty:
                    continue
                t = float(values.quantile(quantile))
                thresholds[f"{dataset}:{column}"] = t
                cats[cat] |= set(values.index[values <= t])
    return cats, thresholds


def _sequence(sample_id: str, dataset: str) -> str:
    # SmartDoc and MIDV-500 ids end with the frame number; campus photos are independent.
    return sample_id if dataset == "campus" else sample_id.rsplit("_", 1)[0]


def worst_frames(frames: pd.DataFrame, ids: set, k: int) -> list[str]:
    """The k frames with the lowest JI among `ids`. `frames` is one method's
    per-frame table.

    Many failures tie at JI = 0. Among ties, wrong detections (largest corner
    error first) come before missed ones, and the picks are spread over
    documents and clips: first at most one frame per document type and clip,
    then one per clip, then any frame.
    """
    part = frames[frames["sample_id"].isin(ids)].copy()
    part["_ce"] = part["corner_err"].astype(float).fillna(-1.0) if "corner_err" in part else -1.0
    part = part.sort_values(["ji", "_ce", "sample_id"], ascending=[True, False, True])
    docs = part["doc_type"] if "doc_type" in part else pd.Series("", index=part.index)
    candidates = [(sid, _sequence(sid, ds), doc) for sid, ds, doc in zip(part["sample_id"], part["dataset"], docs)]

    picked, seqs, doc_types = [], set(), set()
    for level in range(3):
        for sid, seq, doc in candidates:
            if len(picked) == k:
                return picked
            if sid in picked:
                continue
            if level == 0 and (seq in seqs or doc in doc_types):
                continue
            if level == 1 and seq in seqs:
                continue
            picked.append(sid)
            seqs.add(seq)
            doc_types.add(doc)
    return picked


def _corners(row) -> np.ndarray | None:
    p = np.array([[row[f"px{i}"], row[f"py{i}"]] for i in range(4)], dtype=np.float64)
    return p if np.all(np.isfinite(p)) else None


def draw_tile(image: np.ndarray, gt: np.ndarray, preds: dict, colors: dict,
              size: tuple[int, int] = (320, 240), max_pad: float = 0.5) -> np.ndarray:
    """Image with GT and predicted quadrilaterals, letterboxed into `size` (w, h).

    The canvas is extended so that corners outside the image stay visible, by at
    most `max_pad` times the image size on each side.
    """
    h, w = image.shape[:2]
    quads = [np.asarray(gt, np.float64)] + [np.asarray(p, np.float64) for p in preds.values() if p is not None]
    pts = np.concatenate(quads)
    x0 = max(min(0.0, pts[:, 0].min()), -max_pad * w)
    y0 = max(min(0.0, pts[:, 1].min()), -max_pad * h)
    x1 = min(max(w, pts[:, 0].max()), (1 + max_pad) * w)
    y1 = min(max(h, pts[:, 1].max()), (1 + max_pad) * h)

    tw, th = size
    s = min(tw / (x1 - x0), th / (y1 - y0))
    tile = np.full((th, tw, 3), BACKGROUND, np.uint8)
    ox = (tw - (x1 - x0) * s) / 2 - x0 * s
    oy = (th - (y1 - y0) * s) / 2 - y0 * s

    small = cv2.resize(image, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    ix, iy = int(round(ox)), int(round(oy))
    sh, sw = small.shape[:2]
    # Clip the pasted image to the tile (it can be cut when max_pad limits the canvas).
    ax, ay = max(ix, 0), max(iy, 0)
    bx, by = min(ix + sw, tw), min(iy + sh, th)
    if bx > ax and by > ay:
        tile[ay:by, ax:bx] = small[ay - iy:by - iy, ax - ix:bx - ix]

    def poly(q, color, thickness):
        q = np.asarray(q, np.float64) * s + [ox, oy]
        q = np.clip(q, -10 * tw, 10 * tw)  # cv2 needs int32
        cv2.polylines(tile, [np.round(q).astype(np.int32)], True, color, thickness, cv2.LINE_AA)

    poly(gt, GT_COLOR, 3)
    for name, p in preds.items():
        if p is not None:
            poly(p, colors[name], 2)
    return tile


def _caption(width: int, sample_id: str, scores: dict, colors: dict) -> np.ndarray:
    strip = np.full((38, width, 3), 255, np.uint8)
    text = sample_id if len(sample_id) <= 44 else sample_id[:41] + "..."
    cv2.putText(strip, text, (4, 14), FONT, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    x = 4
    for name, ji in scores.items():
        label = f"{method_label(name)} {'-' if ji is None or math.isnan(ji) else f'{ji:.2f}'}"
        cv2.putText(strip, label, (x, 31), FONT, 0.38, colors[name], 1, cv2.LINE_AA)
        x += cv2.getTextSize(label, FONT, 0.38, 1)[0][0] + 10
    return strip


def _label_strip(height: int, text: str, width: int = 70) -> np.ndarray:
    strip = np.full((height, width, 3), 255, np.uint8)
    cv2.putText(strip, "worst", (6, height // 2 - 6), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(strip, f"for {text}", (6, height // 2 + 14), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return strip


def _header(width: int, title: str, colors: dict) -> np.ndarray:
    strip = np.full((52, width, 3), 255, np.uint8)
    cv2.putText(strip, title, (8, 20), FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    x = 8
    for name, color in [("GT", GT_COLOR)] + [(method_label(m), c) for m, c in colors.items()]:
        cv2.line(strip, (x, 40), (x + 22, 40), color, 3, cv2.LINE_AA)
        cv2.putText(strip, name, (x + 28, 44), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        x += 28 + cv2.getTextSize(name, FONT, 0.45, 1)[0][0] + 18
    return strip


def build_grid(title: str, rows: list[tuple[str, list[np.ndarray]]], colors: dict,
               tile_size: tuple[int, int]) -> np.ndarray:
    """rows: (method, tiles with captions). Missing tiles are left blank."""
    k = max(len(t) for _, t in rows)
    tw = tile_size[0]
    gap = 4
    blocks = []
    for method, tiles in rows:
        height = max(t.shape[0] for t in tiles)
        cells = [_label_strip(height, method_label(method))]
        for i in range(k):
            t = tiles[i] if i < len(tiles) else np.full((height, tw, 3), 255, np.uint8)
            cells += [np.full((height, gap, 3), 255, np.uint8), t]
        blocks.append(np.hstack(cells))
        blocks.append(np.full((gap, blocks[-1].shape[1], 3), 255, np.uint8))
    body = np.vstack(blocks[:-1])
    return np.vstack([_header(body.shape[1], title, colors), body])


def save_compact(path, image: np.ndarray, max_bytes: int = 1_000_000) -> Path:
    """Save as JPEG (or PNG if the suffix says so), lowering quality and then size
    until the file is below `max_bytes`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    png = path.suffix.lower() == ".png"
    img = image
    for _ in range(8):
        for q in ([9] if png else [90, 80, 70, 60]):
            params = [cv2.IMWRITE_PNG_COMPRESSION, q] if png else [cv2.IMWRITE_JPEG_QUALITY, q]
            ok, buf = cv2.imencode(path.suffix, img, params)
            if ok and len(buf) <= max_bytes:
                path.write_bytes(buf.tobytes())
                return path
        img = cv2.resize(img, None, fx=0.85, fy=0.85, interpolation=cv2.INTER_AREA)
    raise RuntimeError(f"could not get {path.name} below {max_bytes} bytes")


def write_galleries(results: pd.DataFrame, categories: dict[str, set], samples: dict, reader,
                    out_dir, k: int = 4, tile_size=(320, 240), fmt: str = "jpg",
                    titles: dict | None = None) -> dict:
    """One grid per category: a row per method with its k worst frames. Every tile
    shows the GT and the predictions of all methods. Returns what was picked."""
    out_dir = Path(out_dir)
    frames = per_frame_by_method(results)
    methods = sorted(frames["method"].unique())
    colors = {m: METHOD_COLORS[i % len(METHOD_COLORS)] for i, m in enumerate(methods)}
    by_method = {m: frames[frames["method"] == m] for m in methods}
    lookup = frames.set_index(["method", "sample_id"])

    picked = {}
    for cat, ids in categories.items():
        ids = {i for i in ids if i in samples}
        if not ids:
            print(f"Gallery {cat}: no frames with images, skipped")
            continue
        rows, picked[cat] = [], {}
        for m in methods:
            worst = worst_frames(by_method[m], ids, k)
            picked[cat][m] = []
            tiles = []
            for sid in worst:
                sample = samples[sid]
                preds, scores = {}, {}
                for other in methods:
                    if (other, sid) in lookup.index:
                        r = lookup.loc[(other, sid)]
                        preds[other], scores[other] = _corners(r), float(r["ji_shown"])
                    else:
                        preds[other], scores[other] = None, None
                tile = draw_tile(reader(sample), sample.corners, preds, colors, tile_size)
                tiles.append(np.vstack([tile, _caption(tile_size[0], sid, scores, colors)]))
                r = lookup.loc[(m, sid)]
                picked[cat][m].append({"sample_id": sid, "ji_mean_over_runs": float(r["ji"]),
                                       "shown_run": str(r["shown_run"]), "ji_shown": scores[m]})
            if tiles:
                rows.append((m, tiles))
        if not rows:
            continue
        title = f"{(titles or {}).get(cat) or CATEGORIES.get(cat, cat)} ({len(ids)} frames)"
        grid = build_grid(title, rows, colors, tile_size)
        path = save_compact(out_dir / f"gallery_{cat}.{fmt}", grid)
        print(f"Wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")

    with open(out_dir / "gallery_frames.json", "w") as f:
        json.dump(picked, f, indent=2)
    return picked


# Compact overview: one row per category, one column per method, the worst frame
# of that method only, cropped to the page and the prediction.
OVERVIEW_ROWS = {
    "low_contrast": "Low contrast",
    "clutter": "Clutter",
    "hand": "Hand",
    "outside_visible": "Outside frame",
}
PRED_COLOR = (40, 40, 230)  # BGR red, the same in every column


def focus_window(quads, width: int, height: int, aspect: float, margin: float = 0.15,
                 max_pad: float = 0.5, min_side: float = 0.3) -> tuple[float, float, float, float]:
    """Part of the image plane (x0, y0, x1, y1) to show for `quads`.

    The bounding box of the quadrilaterals is limited to the image plus
    `max_pad` times its size on each side, enlarged by `margin` of its size, made at
    least `min_side` times the long image side, and widened to `aspect` (w / h)
    around its center. The window may extend past the image; that part is drawn
    as padding.
    """
    pts = np.concatenate([np.asarray(q, np.float64).reshape(-1, 2) for q in quads if q is not None])
    x0, y0 = np.maximum(pts.min(axis=0), [-max_pad * width, -max_pad * height])
    x1, y1 = np.minimum(pts.max(axis=0), [(1 + max_pad) * width, (1 + max_pad) * height])
    m = margin * max(x1 - x0, y1 - y0)
    x0, x1, y0, y1 = x0 - m, x1 + m, y0 - m, y1 + m
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = min_side * max(width, height)
    w, h = max(x1 - x0, side, 1.0), max(y1 - y0, side, 1.0)
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def draw_focus_tile(image: np.ndarray, gt: np.ndarray, pred: np.ndarray | None,
                    size: tuple[int, int] = (540, 245), color=PRED_COLOR, **window) -> np.ndarray:
    """GT (green) and one prediction drawn on the part of the image around them."""
    h, w = image.shape[:2]
    tw, th = size
    x0, y0, x1, y1 = focus_window([gt, pred], w, h, tw / th, **window)
    s = tw / (x1 - x0)
    tile = np.full((th, tw, 3), BACKGROUND, np.uint8)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    scaled = cv2.resize(image, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)
    ix, iy = int(round(-x0 * s)), int(round(-y0 * s))
    sh, sw = scaled.shape[:2]
    ax, ay = max(ix, 0), max(iy, 0)
    bx, by = min(ix + sw, tw), min(iy + sh, th)
    if bx > ax and by > ay:
        tile[ay:by, ax:bx] = scaled[ay - iy:by - iy, ax - ix:bx - ix]

    thickness = max(2, round(tw / 180))
    for q, c in ((gt, GT_COLOR), (pred, color)):
        if q is None:
            continue
        q = (np.asarray(q, np.float64) - [x0, y0]) * s
        q = np.clip(q, -10 * tw, 10 * tw)
        cv2.polylines(tile, [np.round(q).astype(np.int32)], True, c, thickness, cv2.LINE_AA)
    return tile


def short_id(sample_id: str, dataset: str) -> str:
    """Background (SmartDoc) or condition and document number (MIDV-500) of a frame."""
    if dataset == "smartdoc":
        return "bg" + sample_id.split("_", 1)[0].replace("background", "")
    if dataset == "midv500":
        return sample_id.rsplit("_", 2)[-2]
    return Path(sample_id).stem[:12]


def _put_label(tile: np.ndarray, text: str, scale: float) -> None:
    thickness = max(1, round(2 * scale))
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thickness)
    pad = max(3, round(6 * scale))
    cv2.rectangle(tile, (0, 0), (tw + 2 * pad, th + base + 2 * pad), (255, 255, 255), -1)
    cv2.putText(tile, text, (pad, pad + th), FONT, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def write_overview(results: pd.DataFrame, categories: dict[str, set], samples: dict, reader, path,
                   rows: dict | None = None, tile_size: tuple[int, int] = (540, 245), gap: int = 8,
                   max_bytes: int = 1_000_000) -> dict:
    """One figure with a row per category and a column per method.

    Each tile is the worst frame of that method in that category (the first
    pick of `worst_frames`, as in the per-category galleries), with the ground
    truth and that method's prediction. For learned methods the drawn
    prediction is the one of the lowest seed and the label gives its JI.
    Returns the picked frames.
    """
    rows = rows or OVERVIEW_ROWS
    frames = per_frame_by_method(results)
    methods = sorted(frames["method"].unique())
    by_method = {m: frames[frames["method"] == m] for m in methods}
    lookup = frames.set_index(["method", "sample_id"])
    tw, th = tile_size
    scale = tw / 540

    def blank(hh, ww):
        return np.full((hh, ww, 3), 255, np.uint8)

    label_w = round(48 * scale)
    header_h = round(44 * scale)
    header = [blank(header_h, label_w)]
    for m in methods:
        cell = blank(header_h, tw)
        text = method_label(m)
        (w_, h_), _ = cv2.getTextSize(text, FONT, 1.1 * scale, max(1, round(2 * scale)))
        cv2.putText(cell, text, ((tw - w_) // 2, (header_h + h_) // 2), FONT, 1.1 * scale, (0, 0, 0),
                    max(1, round(2 * scale)), cv2.LINE_AA)
        header += [blank(header_h, gap), cell]
    blocks = [np.hstack(header)]

    picked = {}
    for cat, title in rows.items():
        ids = {i for i in categories.get(cat, set()) if i in samples}
        if not ids:
            print(f"Overview {cat}: no frames with images, skipped")
            continue
        strip = blank(th, th)
        fs, thick = 0.95 * scale, max(1, round(2 * scale))
        while cv2.getTextSize(title, FONT, fs, thick)[0][0] > th - 8 and fs > 0.3:
            fs *= 0.95
        (w_, h_), _ = cv2.getTextSize(title, FONT, fs, thick)
        cv2.putText(strip, title, ((th - w_) // 2, (th + h_) // 2), FONT, fs, (0, 0, 0), thick, cv2.LINE_AA)
        strip = cv2.rotate(strip, cv2.ROTATE_90_COUNTERCLOCKWISE)
        x = (th - label_w) // 2
        cells = [strip[:, max(0, x):max(0, x) + label_w]]
        picked[cat] = {}
        for m in methods:
            worst = worst_frames(by_method[m], ids, 1)
            if not worst:
                cells += [blank(th, gap), blank(th, tw)]
                continue
            sid = worst[0]
            r = lookup.loc[(m, sid)]
            pred = _corners(r)
            tile = draw_focus_tile(reader(samples[sid]), samples[sid].corners, pred, tile_size)
            ji = float(r["ji_shown"])
            label = f"JI {ji:.2f}" if pred is not None else "no detection"
            _put_label(tile, f"{label}  {short_id(sid, r['dataset'])}", 0.85 * scale)
            cells += [blank(th, gap), tile]
            picked[cat][m] = {"sample_id": sid, "ji_mean_over_runs": float(r["ji"]),
                              "shown_run": str(r["shown_run"]), "ji_shown": ji}
        blocks += [blank(gap, blocks[0].shape[1]), np.hstack(cells)]

    path = save_compact(path, np.vstack(blocks), max_bytes=max_bytes)
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")
    return picked
