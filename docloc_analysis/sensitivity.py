"""One-at-a-time threshold sensitivity for the classical methods.

Each threshold is swept over a range around its tuned default while every
other constructor argument keeps its default. The result is a table with one
row per (parameter, value) and a figure of mean JI and the share of frames
with JI >= 0.9 against the threshold value.
"""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd

from docloc_core.evaluate import run

# Multiples of the default used when no explicit values are given.
DEFAULT_FACTORS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)

COLUMNS = [
    "method", "param", "value", "default", "is_default",
    "n", "mean_ji", "frac_ji_ge_0.9", "mean_corner_err", "failures", "median_time_ms",
]


def constructor_defaults(cls) -> dict:
    params = inspect.signature(cls.__init__).parameters
    return {name: p.default for name, p in params.items()
            if name != "self" and p.default is not inspect.Parameter.empty}


def values_around(default, factors=DEFAULT_FACTORS) -> list:
    """Values default * factor; integer defaults stay integers (>= 1)."""
    if isinstance(default, bool) or not isinstance(default, (int, float)):
        raise TypeError(f"cannot build a range around {default!r}")
    if isinstance(default, int):
        vals = {max(1, int(round(default * f))) for f in factors}
    else:
        vals = {float(default * f) for f in factors}
    vals.add(default)
    return sorted(vals)


def parse_param(spec: str) -> tuple[str, list | None]:
    """'name' -> (name, None); 'name=1,2,3' -> (name, [1, 2, 3])."""
    name, sep, rest = spec.partition("=")
    name = name.strip()
    if not name:
        raise ValueError(f"bad parameter spec {spec!r}")
    if not sep:
        return name, None
    values = []
    for tok in rest.split(","):
        tok = tok.strip()
        if not tok:
            continue
        num = float(tok)
        values.append(int(num) if num.is_integer() and "." not in tok else num)
    if not values:
        raise ValueError(f"no values given in {spec!r}")
    return name, values


def build_grid(cls, params: dict, fixed: dict | None = None) -> tuple[dict, dict]:
    """Check parameter names against the constructor and fill in missing ranges.

    `params` maps a constructor argument to a list of values or None (use
    values_around the default). Returns (base kwargs, grid). The base value of
    each swept parameter is always part of its range.
    """
    defaults = constructor_defaults(cls)
    base = {**defaults, **(fixed or {})}
    unknown = [p for p in params if p not in defaults]
    if unknown:
        raise ValueError(f"{cls.__name__} has no keyword argument(s) {unknown}; "
                         f"available: {sorted(defaults)}")
    grid = {}
    for name, values in params.items():
        center = base[name]
        if values is None:
            values = values_around(center)
        else:
            # Match the type of the default so int arguments stay ints.
            values = [type(center)(v) if isinstance(center, (int, float)) else v for v in values]
        if center not in values:
            values = [*values, center]
        grid[name] = sorted(set(values))
    return base, grid


def _config_name(param: str, value) -> str:
    return f"{param}_{value:g}" if isinstance(value, (int, float)) else f"{param}_{value}"


def _stats(df: pd.DataFrame) -> dict:
    ji = df["ji"].to_numpy(dtype=float)
    err = df["corner_err"].to_numpy(dtype=float)
    return {
        "n": len(df),
        "mean_ji": float(ji.mean()) if len(ji) else float("nan"),
        "frac_ji_ge_0.9": float((ji >= 0.9).mean()) if len(ji) else float("nan"),
        "mean_corner_err": float(np.nanmean(err)) if np.isfinite(err).any() else float("nan"),
        "failures": int((~df["ok"].astype(bool)).sum()),
        "median_time_ms": float(df["time_ms"].median()) if len(df) else float("nan"),
    }


def sweep(cls, grid: dict, samples, out_dir, base: dict | None = None, label: str | None = None,
          reader=None, resume: bool = False, progress: bool = False) -> pd.DataFrame:
    """Evaluate `cls` on `samples` for every value in `grid`, one parameter at a time.

    Per-frame tables go to out_dir/runs/<config>/. The configuration where all
    swept parameters sit at their base value is evaluated once and shared.
    """
    out_dir = Path(out_dir)
    base = dict(constructor_defaults(cls) if base is None else base)
    label = label or getattr(cls, "name", cls.__name__)
    done: dict[tuple, dict] = {}
    rows = []
    for param, values in grid.items():
        for value in values:
            kwargs = {**base, param: value}
            key = tuple(sorted((k, repr(v)) for k, v in kwargs.items()))
            if key not in done:
                is_base = all(kwargs[p] == base[p] for p in grid)
                run_dir = out_dir / "runs" / ("default" if is_base else _config_name(param, value))
                csv = run_dir / "per_frame.csv"
                if not (resume and csv.exists()):
                    run(cls(**kwargs), samples, run_dir, reader=reader, progress=progress)
                done[key] = _stats(pd.read_csv(csv))
            stats = done[key]
            rows.append({"method": label, "param": param, "value": value, "default": base[param],
                         "is_default": value == base[param], **stats})
            print(f"{label} {param}={value!s:<8} mean JI {stats['mean_ji']:.4f}  "
                  f"JI>=0.9 {stats['frac_ji_ge_0.9']:.3f}  failures {stats['failures']}", flush=True)
    return pd.DataFrame(rows, columns=COLUMNS)


def plot_sensitivity(table: pd.DataFrame, out_path, title: str | None = None, ylabel: str = "score"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    params = list(dict.fromkeys(table["param"]))
    fig, axes = plt.subplots(1, len(params), figsize=(4.2 * len(params), 3.2), squeeze=False)
    for ax, param in zip(axes[0], params):
        part = table[table["param"] == param].sort_values("value")
        ax.plot(part["value"], part["mean_ji"], "o-", label="mean JI")
        ax.plot(part["value"], part["frac_ji_ge_0.9"], "s--", label="JI $\\geq$ 0.9")
        ax.axvline(part["default"].iloc[0], color="gray", linestyle=":", linewidth=1, label="default")
        ax.set_xlabel(param)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(ylabel)
    axes[0][0].legend(loc="lower right", fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
