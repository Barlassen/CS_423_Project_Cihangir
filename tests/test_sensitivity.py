import cv2
import numpy as np
import pytest

from docloc_core.api import Sample
from docloc_analysis.sensitivity import (
    build_grid,
    constructor_defaults,
    parse_param,
    plot_sensitivity,
    sweep,
    values_around,
)

GT = np.array([[10, 10], [50, 12], [52, 70], [8, 68]], dtype=np.float32)


class FakeMethod:
    """Perfect at the defaults; the prediction drifts as either threshold moves away."""

    name = "fake"
    calls = 0

    def __init__(self, low: float = 1.0, size: int = 5, other: str = "x"):
        self.low = low
        self.size = size
        FakeMethod.calls += 1

    def predict(self, image_bgr):
        if self.size == 0:
            return None
        shift = 8.0 * abs(self.low - 1.0) + 2.0 * abs(self.size - 5)
        return GT + np.array([shift, 0], dtype=np.float32)


def read_png(sample):
    return cv2.imread(sample.image_path, cv2.IMREAD_COLOR)


@pytest.fixture
def samples(tmp_path):
    out = []
    for i in range(3):
        path = tmp_path / f"img_{i}.png"
        cv2.imwrite(str(path), np.full((80, 64, 3), i, dtype=np.uint8))
        out.append(Sample(f"sd_{i}", "smartdoc", "val", str(path), GT, (210, 297),
                          {"background": "background01", "doc_type": "letter"}))
    return out


def test_constructor_defaults():
    assert constructor_defaults(FakeMethod) == {"low": 1.0, "size": 5, "other": "x"}


def test_values_around_keeps_type_and_default():
    assert values_around(5) == [1, 2, 4, 5, 6, 8, 10, 15]
    vals = values_around(30.0)
    assert 30.0 in vals and all(isinstance(v, float) for v in vals)
    with pytest.raises(TypeError):
        values_around("x")


def test_parse_param():
    assert parse_param("canny_high") == ("canny_high", None)
    name, vals = parse_param("close_size=3, 7,11")
    assert name == "close_size" and vals == [3, 7, 11]
    assert parse_param("t=0.5,1.0")[1] == [0.5, 1.0]
    with pytest.raises(ValueError):
        parse_param("t=")


def test_build_grid_checks_names_and_adds_default():
    base, grid = build_grid(FakeMethod, {"low": [0.5, 2], "size": None})
    assert grid["low"] == [0.5, 1.0, 2.0]
    assert 5 in grid["size"]
    assert base == {"low": 1.0, "size": 5, "other": "x"}
    _, grid = build_grid(FakeMethod, {"size": [3, 7]}, fixed={"size": 4})
    assert grid["size"] == [3, 4, 7]
    with pytest.raises(ValueError, match="available"):
        build_grid(FakeMethod, {"threshold": None})


def test_sweep_one_at_a_time(samples, tmp_path):
    base, grid = build_grid(FakeMethod, {"low": [0.5, 1.0, 1.5], "size": [0, 5, 6]})
    FakeMethod.calls = 0
    table = sweep(FakeMethod, grid, samples, tmp_path / "out", base=base, reader=read_png)

    assert len(table) == 6
    # The shared default configuration is evaluated once: 5 distinct configs.
    assert FakeMethod.calls == 5
    assert (tmp_path / "out" / "runs" / "default" / "per_frame.csv").exists()

    defaults = table[table["is_default"]]
    assert len(defaults) == 2
    assert np.allclose(defaults["mean_ji"], 1.0)
    assert np.allclose(defaults["frac_ji_ge_0.9"], 1.0)

    low = table[table["param"] == "low"].set_index("value")
    assert low.loc[0.5, "mean_ji"] < 1.0
    assert low.loc[0.5, "mean_ji"] == pytest.approx(low.loc[1.5, "mean_ji"])

    missed = table[(table["param"] == "size") & (table["value"] == 0)].iloc[0]
    assert missed["mean_ji"] == 0.0 and missed["failures"] == 3
    assert np.isnan(missed["mean_corner_err"])


def test_sweep_resume_skips_finished_runs(samples, tmp_path):
    base, grid = build_grid(FakeMethod, {"low": [0.5, 1.0]})
    sweep(FakeMethod, grid, samples, tmp_path / "out", base=base, reader=read_png)
    FakeMethod.calls = 0
    again = sweep(FakeMethod, grid, samples, tmp_path / "out", base=base, reader=read_png, resume=True)
    assert FakeMethod.calls == 0
    assert len(again) == 2


def test_plot_writes_png(samples, tmp_path):
    base, grid = build_grid(FakeMethod, {"low": [0.5, 1.0], "size": [5, 6]})
    table = sweep(FakeMethod, grid, samples, tmp_path / "out", base=base, reader=read_png)
    path = plot_sensitivity(table, tmp_path / "fig" / "fake.png", title="fake")
    assert path.exists() and path.stat().st_size > 0
