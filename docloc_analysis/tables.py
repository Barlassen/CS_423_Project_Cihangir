"""Result tables over the per-frame outputs of the evaluation runner.

Each run directory holds a per_frame.csv (or per_frame.csv.gz) written by
docloc_core.evaluate. Runs of the learned methods are named <method>_s<seed>
(m3_s0, m3_s1, ...); for those we report mean and standard deviation over the
seeds. Classical methods have a single run named after the method (m1, m2).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

GROUP_KEYS = {"smartdoc": "background", "midv500": "condition", "campus": "surface"}
DATASET_TITLES = {"smartdoc": "SmartDoc", "midv500": "MIDV-500", "campus": "Campus"}
MIDV_CONDITIONS = ["TS", "TA", "KS", "KA", "HS", "HA", "PS", "PA", "CS", "CA"]
ALL = "All"

METRICS = {
    "mean_ji": "mean JI",
    "frac_ji_ge_0.9": "JI >= 0.9 (%)",
    "mean_corner_err": "corner error",
}
# Higher is better for every metric except the corner error.
LOWER_IS_BETTER = {"mean_corner_err"}

_SEED_RE = re.compile(r"^(?P<method>.+)_s(?P<seed>\d+)$")
_PER_FRAME_NAMES = ("per_frame.csv.gz", "per_frame.csv")


def split_run_name(name: str) -> tuple[str, int | None]:
    m = _SEED_RE.match(name)
    if m:
        return m.group("method"), int(m.group("seed"))
    return name, None


def method_label(method: str) -> str:
    return method.upper() if re.fullmatch(r"m\d+", method) else method


def per_frame_file(run_dir: Path) -> Path | None:
    for name in _PER_FRAME_NAMES:
        if (run_dir / name).exists():
            return run_dir / name
    return None


def find_runs(final_dir, methods=None) -> list[dict]:
    """List run directories under `final_dir` that contain per-frame results."""
    runs = []
    for d in sorted(Path(final_dir).iterdir()):
        if not d.is_dir():
            continue
        path = per_frame_file(d)
        if path is None:
            continue
        method, seed = split_run_name(d.name)
        if methods and method not in methods:
            continue
        runs.append({"run": d.name, "method": method, "seed": seed, "path": path})
    return runs


def load_results(final_dir, methods=None) -> pd.DataFrame:
    """All per-frame rows of all runs, with run, method and seed columns added."""
    runs = find_runs(final_dir, methods)
    if not runs:
        raise FileNotFoundError(f"no per_frame.csv[.gz] found under {final_dir}")
    parts = []
    for r in runs:
        df = pd.read_csv(r["path"], dtype={"background": str, "condition": str, "surface": str,
                                           "doc_type": str, "sample_id": str})
        df["run"] = r["run"]
        df["method"] = r["method"]
        df["seed"] = r["seed"] if r["seed"] is not None else -1
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    for key in ("background", "condition", "surface", "doc_type"):
        df[key] = df[key].fillna("")
    df["ok"] = df["ok"].astype(str).str.lower().isin(["true", "1"])
    return df


def check_same_frames(results: pd.DataFrame) -> list[str]:
    """Return warnings for runs that were not evaluated on the same frames."""
    warnings = []
    for dataset, part in results.groupby("dataset"):
        ids = {run: frozenset(g["sample_id"]) for run, g in part.groupby("run")}
        reference = max(ids.values(), key=len)
        for run, s in ids.items():
            if s != reference:
                warnings.append(f"{run}: {len(s)} {dataset} frames, other runs have {len(reference)}")
    return warnings


def _frame_stats(df: pd.DataFrame) -> dict:
    ce = df["corner_err"].astype(float)
    return {
        "n": len(df),
        "mean_ji": float(df["ji"].mean()),
        "frac_ji_ge_0.9": float((df["ji"] >= 0.9).mean()),
        "mean_corner_err": float(ce.mean()) if ce.notna().any() else math.nan,
        "failures": int((~df["ok"]).sum()),
    }


def run_stats(results: pd.DataFrame) -> pd.DataFrame:
    """Per run statistics for every dataset (group 'All') and every group within it."""
    rows = []
    for (method, run, seed, dataset), part in results.groupby(["method", "run", "seed", "dataset"], sort=True):
        key = GROUP_KEYS.get(dataset)
        base = {"method": method, "run": run, "seed": seed, "dataset": dataset, "key": key}
        rows.append({**base, "group": ALL, **_frame_stats(part)})
        if key is None:
            continue
        for value, g in part.groupby(key, sort=True):
            if value == "":
                continue
            rows.append({**base, "group": value, **_frame_stats(g)})
    return pd.DataFrame(rows)


def aggregate_seeds(stats: pd.DataFrame, by=("method", "dataset", "key", "group")) -> pd.DataFrame:
    """Mean and sample standard deviation of each metric over the runs of a method.

    The std is NaN for methods with a single run.
    """
    rows = []
    for keys, part in stats.groupby(list(by), sort=False, dropna=False):
        row = dict(zip(by, keys))
        row["n"] = int(part["n"].max())
        row["n_runs"] = len(part)
        row["failures"] = float(part["failures"].mean())  # missed detections, mean over runs
        for m in METRICS:
            values = part[m].astype(float).dropna()
            row[m] = float(values.mean()) if len(values) else math.nan
            row[m + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _group_order(dataset: str, groups) -> list[str]:
    groups = [g for g in groups if g != ALL]
    if dataset == "midv500":
        known = [c for c in MIDV_CONDITIONS if c in groups]
        return known + sorted(g for g in groups if g not in MIDV_CONDITIONS)
    return sorted(groups)


def _scale(metric: str) -> float:
    return 100.0 if metric == "frac_ji_ge_0.9" else 1.0


def _decimals(metric: str) -> int:
    return 1 if metric == "frac_ji_ge_0.9" else 3


def format_value(mean: float, std: float, metric: str, latex: bool = False) -> str:
    if mean is None or math.isnan(mean):
        return "-"
    k, d = _scale(metric), _decimals(metric)
    text = f"{mean * k:.{d}f}"
    if std is not None and not math.isnan(std):
        pm = r" \pm " if latex else " ± "
        text = f"{text}{pm}{std * k:.{d}f}"
        if latex:
            text = f"${text}$"
    return text


def _best_methods(row: pd.Series, metric: str, methods: list[str]) -> set[str]:
    values = {m: row.get(m) for m in methods}
    values = {m: v for m, v in values.items() if v is not None and not math.isnan(v)}
    if len(values) < 2:
        return set()
    d = _decimals(metric)
    rounded = {m: round(v * _scale(metric), d) for m, v in values.items()}
    best = min(rounded.values()) if metric in LOWER_IS_BETTER else max(rounded.values())
    return {m for m, v in rounded.items() if v == best}


def group_table(agg: pd.DataFrame, dataset: str, metric: str = "mean_ji") -> dict | None:
    """Rows = groups of `dataset` plus 'All', columns = methods.

    Returns a dict with the header, the numeric cells and the std cells, or None
    when no method has results on this dataset.
    """
    part = agg[agg["dataset"] == dataset]
    if part.empty:
        return None
    methods = sorted(part["method"].unique())
    groups = _group_order(dataset, part["group"].unique()) + [ALL]
    mean = part.pivot_table(index="group", columns="method", values=metric, aggfunc="first", dropna=False)
    std = part.pivot_table(index="group", columns="method", values=metric + "_std", aggfunc="first",
                           dropna=False)
    n = part.groupby("group")["n"].max()
    return {
        "dataset": dataset,
        "key": GROUP_KEYS.get(dataset, "group"),
        "metric": metric,
        "methods": methods,
        "groups": groups,
        "n": n.reindex(groups).astype(int).tolist(),
        "mean": mean.reindex(index=groups, columns=methods),
        "std": std.reindex(index=groups, columns=methods),
    }


def _table_cells(table: dict, latex: bool) -> list[list[str]]:
    metric, methods = table["metric"], table["methods"]
    rows = []
    for g, n in zip(table["groups"], table["n"]):
        mean_row, std_row = table["mean"].loc[g], table["std"].loc[g]
        best = _best_methods(mean_row, metric, methods)
        cells = [g, str(n)]
        for m in methods:
            text = format_value(mean_row[m], std_row[m], metric, latex)
            if latex and m in best:
                # \boldmath so that values in math mode are bold too
                text = r"\textbf{" + (r"\boldmath" if text.startswith("$") else "") + text + "}"
            elif not latex and m in best:
                text = f"**{text}**"
            cells.append(text)
        rows.append(cells)
    return rows


def to_markdown(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def latex_escape(text: str) -> str:
    return (str(text).replace("\\", r"\textbackslash{}").replace("_", r"\_")
            .replace("%", r"\%").replace("&", r"\&").replace("#", r"\#"))


def to_latex(header: list[str], rows: list[list[str]], caption: str, label: str,
             rule_before_last: bool = True, wide: bool = False) -> str:
    cols = "@{}l" + "r" * (len(header) - 1) + "@{}"
    env = "table*" if wide else "table"
    out = [r"\begin{%s}[t]" % env, r"\centering", r"\caption{" + caption + "}", r"\label{" + label + "}",
           r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{" + cols + "}", r"\toprule",
           " & ".join(header) + r" \\", r"\midrule"]
    for i, r in enumerate(rows):
        if rule_before_last and i == len(rows) - 1 and len(rows) > 1:
            out.append(r"\midrule")
        out.append(" & ".join(r) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{%s}" % env]
    return "\n".join(out) + "\n"


def _seed_note(agg: pd.DataFrame) -> str:
    multi = agg.groupby("method")["n_runs"].max()
    multi = multi[multi > 1]
    if multi.empty:
        return ""
    names = ", ".join(f"{method_label(m)} ({n} seeds)" for m, n in multi.items())
    return f"Mean $\\pm$ std over seeds for {names}."


def render_group_table(table: dict, agg: pd.DataFrame) -> tuple[str, str]:
    metric = table["metric"]
    title = DATASET_TITLES.get(table["dataset"], table["dataset"])
    labels = [method_label(m) for m in table["methods"]]
    md_header = [table["key"], "n"] + labels
    tex_header = [table["key"].capitalize(), "$n$"] + labels

    md = f"{title} by {table['key']}, {METRICS[metric]}\n\n" + to_markdown(md_header, _table_cells(table, False))
    tex_metric = {"mean_ji": r"mean $\JI$", "frac_ji_ge_0.9": r"share of frames with $\JI\ge0.9$ (\%)",
                  "mean_corner_err": "mean corner error"}[metric]
    caption = f"{title} test set by {table['key']}: {tex_metric}. Best value per row in bold."
    note = _seed_note(agg[agg["dataset"] == table["dataset"]])
    if note:
        caption += " " + note
    label = f"tab:{table['dataset']}_{table['key']}_{metric.replace('.', '').replace('_', '')}"
    tex = to_latex(tex_header, _table_cells(table, True), caption, label)
    return md, tex


def overall_table(agg: pd.DataFrame) -> tuple[str, str] | None:
    """One row per method, mean JI / share >= 0.9 / corner error for every test set."""
    part = agg[agg["group"] == ALL]
    if part.empty:
        return None
    datasets = [d for d in GROUP_KEYS if d in set(part["dataset"])]
    datasets += sorted(set(part["dataset"]) - set(datasets))
    methods = sorted(part["method"].unique())
    metrics = list(METRICS)

    cells = {}
    for _, r in part.iterrows():
        cells[(r["method"], r["dataset"])] = r

    def rows(latex):
        out = []
        for m in methods:
            row = [method_label(m)]
            for d in datasets:
                r = cells.get((m, d))
                for metric in metrics:
                    if r is None:
                        row.append("-")
                    else:
                        row.append(format_value(r[metric], r[metric + "_std"], metric, latex))
            out.append(row)
        return out

    short = {"mean_ji": "JI", "frac_ji_ge_0.9": "JI>=0.9 (%)", "mean_corner_err": "CE"}
    md_header = ["Method"] + [f"{DATASET_TITLES.get(d, d)} {short[m]}" for d in datasets for m in metrics]
    md = "All test sets\n\n" + to_markdown(md_header, rows(False))

    tex_short = {"mean_ji": r"$\JI$", "frac_ji_ge_0.9": r"$\ge0.9$", "mean_corner_err": r"$\CE$"}
    k = len(metrics)
    top = ["Method"] + [r"\multicolumn{%d}{c}{%s}" % (k, DATASET_TITLES.get(d, d)) for d in datasets]
    rules = " ".join(r"\cmidrule(lr){%d-%d}" % (2 + i * k, 1 + (i + 1) * k) for i in range(len(datasets)))
    sub = [""] + [tex_short[m] for _ in datasets for m in metrics]
    caption = (r"Results on all test sets: mean $\JI$, share of frames with $\JI\ge0.9$ (\%) and mean "
               r"corner error $\CE$ (fraction of the page diagonal, frames with a detection only).")
    note = _seed_note(part)
    if note:
        caption += " " + note
    lines = [r"\begin{table*}[t]", r"\centering", r"\caption{" + caption + "}", r"\label{tab:overall}",
             r"\begin{tabular}{l" + "r" * (k * len(datasets)) + "}", r"\toprule",
             " & ".join(top) + r" \\", rules, " & ".join(sub) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows(True)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return md, "\n".join(lines) + "\n"


def subset_table(results: pd.DataFrame, subsets: dict[str, set], metric: str = "mean_ji",
                 caption: str = "", label: str = "tab:subsets", wide: bool = False) -> tuple[str, str] | None:
    """Rows = named frame subsets (sets of sample_id), columns = methods."""
    stats = []
    for name, ids in subsets.items():
        part = results[results["sample_id"].isin(ids)]
        for (method, run), g in part.groupby(["method", "run"]):
            stats.append({"method": method, "run": run, "dataset": "", "key": "subset", "group": name,
                          **_frame_stats(g)})
    if not stats:
        return None
    agg = aggregate_seeds(pd.DataFrame(stats))
    methods = sorted(agg["method"].unique())
    names = [s for s in subsets if s in set(agg["group"])]
    table = {
        "metric": metric,
        "methods": methods,
        "groups": names,
        "n": [int(agg.loc[agg["group"] == s, "n"].max()) for s in names],
        "mean": agg.pivot_table(index="group", columns="method", values=metric, dropna=False).reindex(
            index=names, columns=methods),
        "std": agg.pivot_table(index="group", columns="method", values=metric + "_std",
                               dropna=False).reindex(index=names, columns=methods),
    }
    labels = [method_label(m) for m in methods]
    md = to_markdown(["subset", "n"] + labels, _table_cells(table, False))
    rows = _table_cells(table, True)
    for r in rows:
        r[0] = latex_escape(r[0])
    note = _seed_note(agg)
    tex = to_latex(["Subset", "$n$"] + labels, rows, (caption + " " + note).strip(), label,
                   rule_before_last=False, wide=wide)
    return md, tex


def write_tables(results: pd.DataFrame, out_dir) -> list[Path]:
    """Write all group tables, the overall table and the numeric statistics."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = aggregate_seeds(run_stats(results))
    written = []

    path = out_dir / "group_stats.csv"
    agg.to_csv(path, index=False, float_format="%.6g")
    written.append(path)

    overall = overall_table(agg)
    if overall:
        for text, ext in zip(overall, ("md", "tex")):
            path = out_dir / f"overall.{ext}"
            path.write_text(text)
            written.append(path)

    for dataset in GROUP_KEYS:
        if dataset not in set(agg["dataset"]):
            print(f"No results for {dataset}, skipping its tables")
            continue
        for metric in ("mean_ji", "frac_ji_ge_0.9"):
            table = group_table(agg, dataset, metric)
            if table is None:
                continue
            name = f"{dataset}_{table['key']}_{metric.replace('.', '')}"
            for text, ext in zip(render_group_table(table, agg), ("md", "tex")):
                path = out_dir / f"{name}.{ext}"
                path.write_text(text)
                written.append(path)
    return written


def per_frame_by_method(results: pd.DataFrame) -> pd.DataFrame:
    """Collapse seeds: one row per (method, sample_id).

    JI and corner error are averaged over the seeds; the predicted corners are
    those of the lowest seed, so a drawn quadrilateral is a real prediction.
    ji_shown is the JI of that prediction.
    """
    corner_cols = [f"p{a}{i}" for i in range(4) for a in "xy"]
    first = (results.sort_values("seed")
             .drop_duplicates(["method", "sample_id"], keep="first")
             .set_index(["method", "sample_id"]))
    means = results.groupby(["method", "sample_id"])[["ji", "corner_err"]].mean()
    out = first.drop(columns=["ji", "corner_err"]).join(means)
    out["shown_run"] = first["run"]
    out["ji_shown"] = first["ji"]
    keep = ["dataset", "background", "condition", "surface", "doc_type", "ji", "corner_err", "ok",
            "shown_run", "ji_shown"] + corner_cols
    return out[keep].reset_index()


def _is_convex(q: np.ndarray) -> bool:
    edges = np.roll(q, -1, axis=0) - q
    cross = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    return bool(np.all(cross > 0) or np.all(cross < 0))


def _area(q: np.ndarray) -> float:
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def shape_stats(results: pd.DataFrame, gt: dict) -> pd.DataFrame:
    """Shape of the predicted quadrilaterals per run and dataset.

    Share of detections that are not convex (concave or self-intersecting), and
    the area of the prediction relative to the ground truth (median, share below
    half and above twice). `gt` maps sample_id to the (4, 2) ground-truth corners.
    """
    corner_cols = [f"p{a}{i}" for i in range(4) for a in "xy"]
    rows = []
    for (method, run, seed, dataset), part in results.groupby(["method", "run", "seed", "dataset"]):
        convex, ratio = [], []
        for sid, values in zip(part["sample_id"], part[corner_cols].to_numpy(float)):
            if sid not in gt or not np.all(np.isfinite(values)):
                continue
            q = values.reshape(4, 2)
            convex.append(_is_convex(q))
            g = _area(np.asarray(gt[sid], float))
            if g > 0:
                ratio.append(_area(q) / g)
        if not convex:
            continue
        ratio = np.array(ratio)
        rows.append({"method": method, "run": run, "seed": seed, "dataset": dataset,
                     "detections": len(convex), "non_convex": 1 - float(np.mean(convex)),
                     "area_ratio_median": float(np.median(ratio)),
                     "area_below_half": float(np.mean(ratio < 0.5)),
                     "area_above_twice": float(np.mean(ratio > 2.0))})
    return pd.DataFrame(rows)


def shape_table(stats: pd.DataFrame) -> tuple[str, str, pd.DataFrame]:
    """Mean (and std over seeds) of the shape statistics per method and dataset."""
    cols = ["detections", "non_convex", "area_ratio_median", "area_below_half", "area_above_twice"]
    agg = stats.groupby(["method", "dataset"])[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg = agg.reset_index()

    order = {d: i for i, d in enumerate(GROUP_KEYS)}
    agg = agg.sort_values(["dataset", "method"], key=lambda c: c.map(order) if c.name == "dataset" else c)

    def cell(r, c, pct, latex):
        k = 100.0 if pct else 1.0
        d = 1 if pct else 2
        text = f"{r[c + '_mean'] * k:.{d}f}"
        if not math.isnan(r[c + "_std"]):
            text = f"${text} \\pm {r[c + '_std'] * k:.{d}f}$" if latex else f"{text} ± {r[c + '_std'] * k:.{d}f}"
        return text

    def rows(latex):
        out = []
        for _, r in agg.iterrows():
            out.append([DATASET_TITLES.get(r["dataset"], r["dataset"]), method_label(r["method"]),
                        f"{r['detections_mean']:.0f}", cell(r, "non_convex", True, latex),
                        cell(r, "area_ratio_median", False, latex), cell(r, "area_below_half", True, latex),
                        cell(r, "area_above_twice", True, latex)])
        return out

    header = ["Set", "Method", "detections", "non-convex (%)", "median area ratio",
              "area < 0.5 GT (%)", "area > 2 GT (%)"]
    md = to_markdown(header, rows(False))
    # The LaTeX version fits one column: the test set becomes a heading row and
    # the number of detections is left out (it is in the Markdown version).
    tex_header = ["Method", r"Non-convex (\%)", "Area ratio", r"$<0.5$ (\%)", r"$>2$ (\%)"]
    caption = (r"Shape of the predicted quadrilaterals: share of non-convex (concave or "
               r"self-intersecting) predictions, median ratio of predicted to ground-truth area, and "
               r"share of predictions with less than half or more than twice the ground-truth area. "
               r"Mean $\pm$ std over seeds for the learned methods.")
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{" + caption + "}", r"\label{tab:shapes}",
             r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}l" + "r" * (len(tex_header) - 1) + "@{}}", r"\toprule",
             " & ".join(tex_header) + r" \\"]
    current = None
    for r in rows(True):
        if r[0] != current:
            current = r[0]
            lines += [r"\midrule", r"\multicolumn{%d}{@{}l}{\emph{%s}} \\" % (len(tex_header), current)]
        lines.append(" & ".join([r[1]] + r[3:]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return md, "\n".join(lines) + "\n", agg
