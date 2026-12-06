import cv2
import numpy as np
import pytest

from docloc_core.api import Method
from docloc_hough.m2 import HoughM2, merge_segments, split_orientations


def textured_background(h, w, seed=0):
    rng = np.random.default_rng(seed)
    coarse = cv2.resize(rng.uniform(70, 140, (h // 40, w // 40)), (w, h), interpolation=cv2.INTER_CUBIC)
    fine = cv2.GaussianBlur(rng.normal(0, 25, (h, w)), (0, 0), 1.0)
    gray = np.clip(coarse + fine, 0, 255)
    for _ in range(80):
        x, y = rng.integers(0, w), rng.integers(0, h)
        dx, dy = rng.integers(-60, 61), rng.integers(-8, 9)
        cv2.line(gray, (int(x), int(y)), (int(x + dx), int(y + dy)), float(rng.uniform(20, 60)), 2)
    return np.clip(gray[..., None] * np.array([0.8, 0.95, 1.1]), 0, 255).astype(np.uint8)


def page_image(corners, h=720, w=960, seed=0):
    img = textured_background(h, w, seed)
    cv2.fillPoly(img, [np.round(corners).astype(np.int32)], (235, 238, 240))
    # Ruled lines inside the page: long, straight and high contrast, so they
    # compete with the page border for the top lines of their group.
    tl, tr, br, bl = corners
    for t in np.linspace(0.15, 0.85, 8):
        a = tl + t * (bl - tl) + 0.1 * (tr - tl)
        b = tr + t * (br - tr) - 0.1 * (tr - tl)
        cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), (40, 40, 40), 2)
    return img


def corner_dist(pred, gt):
    return min(np.linalg.norm(np.roll(pred, k, axis=0) - gt, axis=1).max() for k in range(4))


def rotated_rect(angle_deg, half_w, half_h, center):
    a = np.deg2rad(angle_deg)
    base = np.array([[-half_w, -half_h], [half_w, -half_h], [half_w, half_h], [-half_w, half_h]],
                    dtype=np.float32)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
    return base @ rot.T + np.asarray(center, dtype=np.float32)


PAGE = np.array([[260, 110], [700, 140], [740, 640], [210, 600]], dtype=np.float32)


def test_implements_method_protocol():
    m = HoughM2()
    assert isinstance(m, Method)
    assert m.name


def test_finds_page_on_textured_background():
    pred = HoughM2().predict(page_image(PAGE))
    assert pred is not None
    assert pred.shape == (4, 2) and pred.dtype == np.float32
    assert corner_dist(pred, PAGE) < 8


def test_output_is_in_input_coordinates():
    big = PAGE * 2
    pred = HoughM2(working_size=640).predict(page_image(big, h=1440, w=1920, seed=1))
    assert pred is not None
    assert corner_dist(pred, big) < 12


def test_rotated_page():
    # At 35 degrees neither family of page sides is close to the image axes.
    corners = rotated_rect(35, 180, 240, (480, 360))
    pred = HoughM2().predict(page_image(corners, seed=2))
    assert pred is not None
    assert corner_dist(pred, corners) < 6
    # Geometric order: clockwise in image coordinates, TL has the smallest x + y.
    x, y = pred[:, 0], pred[:, 1]
    assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0
    assert np.argmin(pred.sum(axis=1)) == 0


def test_strong_perspective():
    # Opposite sides far from parallel (about 25 degrees apart).
    corners = np.array([[380, 120], [600, 120], [820, 640], [140, 640]], dtype=np.float32)
    pred = HoughM2().predict(page_image(corners, seed=3))
    assert pred is not None
    assert corner_dist(pred, corners) < 8


def test_corner_outside_image():
    # The bottom-right corner is 50 px right of the 960 px wide frame.
    corners = np.array([[300, 150], [900, 80], [1010, 600], [350, 680]], dtype=np.float32)
    pred = HoughM2().predict(page_image(corners, seed=4))
    assert pred is not None
    assert corner_dist(pred, corners) < 8
    assert pred[:, 0].max() > 960


def test_corner_beyond_margin_is_rejected():
    # With no margin, intersections must stay inside the image.
    corners = np.array([[300, 150], [900, 80], [1010, 600], [350, 680]], dtype=np.float32)
    pred = HoughM2(margin=0.0).predict(page_image(corners, seed=4))
    assert pred is None or np.all(pred[:, 0] <= 960)


def test_grayscale_input():
    gray = cv2.cvtColor(page_image(PAGE), cv2.COLOR_BGR2GRAY)
    pred = HoughM2().predict(gray)
    assert pred is not None
    assert corner_dist(pred, PAGE) < 6


def test_blank_image_returns_none():
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    assert HoughM2().predict(img) is None


@pytest.mark.parametrize("canny_high,hough_threshold", [(30, 20), (50, 40), (100, 60)])
def test_thresholds_are_configurable(canny_high, hough_threshold):
    m = HoughM2(canny_high=canny_high, hough_threshold=hough_threshold)
    assert m.canny_high == canny_high and m.hough_threshold == hough_threshold
    pred = m.predict(page_image(PAGE))
    assert pred is not None
    assert corner_dist(pred, PAGE) < 8


def test_lines_per_group_is_capped():
    assert HoughM2(lines_per_group=100).lines_per_group == 20
    assert HoughM2(lines_per_group=1).lines_per_group == 2


def segment(center, angle_deg, length):
    a = np.deg2rad(angle_deg)
    d = 0.5 * length * np.array([np.cos(a), np.sin(a)])
    c = np.asarray(center, dtype=np.float64)
    return np.concatenate([c - d, c + d])


def test_split_orientations_off_axis():
    # Two families at 30 and 115 degrees, plus one near the 0/180 wrap-around.
    segs = np.array([
        segment((100, 100), 30, 120), segment((200, 150), 28, 80), segment((300, 220), 33, 60),
        segment((150, 300), 115, 100), segment((260, 260), 112, 90), segment((320, 120), 119, 70),
    ])
    a, b = split_orientations(segs)
    assert a.sum() == 3 and b.sum() == 3
    assert len(set(a[:3])) == 1 and len(set(a[3:])) == 1 and a[0] != a[3]

    wrap = np.array([segment((100, 100), 2, 100), segment((100, 200), 178, 100),
                     segment((300, 100), 90, 100), segment((350, 100), 88, 100)])
    a, b = split_orientations(wrap)
    assert a[0] == a[1] and a[2] == a[3] and a[0] != a[2]


def test_merge_segments():
    segs = np.array([
        [0, 100, 100, 100],     # one line in two pieces with a gap
        [150, 101, 300, 101],
        [20, 102, 120, 102],    # duplicate of the first piece, 2 px away
        [0, 200, 250, 200],     # a separate parallel line
        [0, 100, 300, 130],     # crosses the first line at an angle of about 6 degrees
    ], dtype=np.float64)
    lines = merge_segments(segs, angle_tol=3.0, offset_tol=5.0)
    assert len(lines) == 3
    assert [ln[2] for ln in lines] == sorted((ln[2] for ln in lines), reverse=True)

    horizontal = [ln for ln in lines if abs(ln[1][1]) < 0.02]
    assert len(horizontal) == 2
    merged = min(horizontal, key=lambda ln: ln[0][1])
    assert 99 < merged[0][1] < 103
    # Covered length (0-120 and 150-300), not the summed length of the pieces.
    assert merged[2] == pytest.approx(270, abs=5)
