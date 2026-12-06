"""M2: Hough quadrilateral search.

Edges -> probabilistic Hough segments -> two orientation families -> merged
lines, refitted to the edge pixels -> every 2 + 2 combination of lines is a
candidate quadrilateral whose corners are the line intersections. Candidates are scored by how much of
their outline lies on image edges, by their area and by how regular their
corner angles are. This is a simplified version of the quadrilateral search
of Tropin et al. (2021). Because corners are line intersections, they can lie
outside the image, so pages with a corner out of the frame are still found.

The two thresholds we tune:

canny_high
    Upper Canny threshold (lower one fixed at half of it, as in M1).
hough_threshold
    Accumulator vote threshold of cv2.HoughLinesP. Low values return many
    short, noisy segments; high values can lose a weak page border.
"""
from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

from docloc_core.api import order_corners


class HoughM2:
    name = "M2-hough"

    def __init__(
        self,
        canny_high: float = 30.0,
        hough_threshold: int = 40,
        working_size: int = 640,
        blur_size: int = 5,
        min_line_frac: float = 0.05,
        max_gap_frac: float = 0.005,
        max_segments: int = 300,
        lines_per_group: int = 16,
        angle_tol: float = 3.0,
        offset_tol: float = 0.01,
        margin: float = 0.25,
        min_area_frac: float = 0.05,
        min_side_support: float = 0.3,
        min_angle: float = 30.0,
        edge_tol: int = 2,
        orient_tol: float = 20.0,
        outside_weight: float = 0.5,
        area_weight: float = 0.25,
        angle_weight: float = 0.5,
        refit_iters: int = 2,
    ):
        self.canny_high = float(canny_high)
        self.hough_threshold = int(hough_threshold)
        self.working_size = int(working_size)
        self.blur_size = int(blur_size)
        self.min_line_frac = float(min_line_frac)
        self.max_gap_frac = float(max_gap_frac)
        self.max_segments = int(max_segments)
        # There are (K choose 2)^2 candidate quads, so K is capped.
        self.lines_per_group = max(2, min(int(lines_per_group), 20))
        self.angle_tol = float(angle_tol)
        self.offset_tol = float(offset_tol)
        self.margin = float(margin)
        self.min_area_frac = float(min_area_frac)
        self.min_side_support = float(min_side_support)
        self.min_angle = float(min_angle)
        self.edge_tol = int(edge_tol)
        self.orient_tol = float(orient_tol)
        self.outside_weight = float(outside_weight)
        self.area_weight = float(area_weight)
        self.angle_weight = float(angle_weight)
        self.refit_iters = int(refit_iters)

    def predict(self, image_bgr: np.ndarray) -> np.ndarray | None:
        h, w = image_bgr.shape[:2]
        scale = min(1.0, self.working_size / max(h, w))
        small = image_bgr
        if scale < 1.0:
            small = cv2.resize(image_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        gray = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        quad = self.find_quad(gray)
        if quad is None:
            return None
        return order_corners(quad / scale)

    def find_quad(self, gray: np.ndarray) -> np.ndarray | None:
        """Best quadrilateral in working-resolution pixels, or None."""
        if self.blur_size > 1:
            gray = cv2.GaussianBlur(gray, (self.blur_size, self.blur_size), 0)
        edges = cv2.Canny(gray, self.canny_high / 2, self.canny_high)
        segments = self.segments(edges)
        if len(segments) < 4:
            return None

        group_a, group_b = split_orientations(segments)
        offset_tol = self.offset_tol * np.hypot(*gray.shape)
        lines_a = merge_segments(segments[group_a], self.angle_tol, offset_tol)[: self.lines_per_group]
        lines_b = merge_segments(segments[group_b], self.angle_tol, offset_tol)[: self.lines_per_group]
        if len(lines_a) < 2 or len(lines_b) < 2:
            return None

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        lines = self._refit(lines_a + lines_b, edges, gx, gy)
        return self._best_quad(lines[: len(lines_a)], lines[len(lines_a):], edges, gx, gy)

    def _refit(self, lines, edges, gx, gy):
        """Refit lines to the edge pixels along them.

        A line built from Hough segment endpoints can be off by a degree when
        the border is broken into short pieces, which moves far corners by
        several pixels. Each iteration refits every line to the edge pixels
        within edge_tol + 1 of it whose gradient is close to its normal.
        """
        ys, xs = np.nonzero(edges)
        if len(xs) == 0 or self.refit_iters < 1:
            return lines
        pts = np.stack([xs, ys], axis=1).astype(np.float32)
        g = np.stack([gx[ys, xs], gy[ys, xs]], axis=1)
        g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-6
        x, y = xs.astype(np.float64), ys.astype(np.float64)
        moments = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)

        p = np.array([ln[0] for ln in lines])
        d = np.array([ln[1] for ln in lines])
        cos_tol = np.cos(np.deg2rad(self.orient_tol))
        for _ in range(self.refit_iters):
            n = np.stack([-d[:, 1], d[:, 0]], axis=1).astype(np.float32)
            dist = np.abs(pts @ n.T - np.sum(p * n, axis=1).astype(np.float32))
            near = (dist <= self.edge_tol + 1) & (np.abs(g @ n.T) >= cos_tol)
            s = near.T.astype(np.float64) @ moments  # per line: count and raw moments
            count = s[:, 0]
            ok = count >= 10
            c = np.where(ok, 1.0 / np.maximum(count, 1), 0.0)
            mx, my = s[:, 1] * c, s[:, 2] * c
            cxx, cxy, cyy = s[:, 3] * c - mx * mx, s[:, 4] * c - mx * my, s[:, 5] * c - my * my
            angle = 0.5 * np.arctan2(2 * cxy, cxx - cyy)  # principal axis of the pixel cloud
            new_d = np.stack([np.cos(angle), np.sin(angle)], axis=1)
            new_d *= np.sign(np.sum(new_d * d, axis=1, keepdims=True) + 1e-12)
            # Keep the old line if too few pixels support it or the fit turned away.
            ok &= np.sum(new_d * d, axis=1) >= np.cos(np.deg2rad(self.angle_tol))
            p = np.where(ok[:, None], np.stack([mx, my], axis=1), p)
            d = np.where(ok[:, None], new_d, d)
        return [(p[i], d[i], lines[i][2]) for i in range(len(lines))]

    def segments(self, edges: np.ndarray) -> np.ndarray:
        """Hough segments as an (N, 4) float array of x1, y1, x2, y2, longest first."""
        size = max(edges.shape)
        segs = cv2.HoughLinesP(
            edges, 1, np.pi / 180, self.hough_threshold,
            minLineLength=max(5.0, self.min_line_frac * size),
            maxLineGap=max(1.0, self.max_gap_frac * size),
        )
        if segs is None:
            return np.zeros((0, 4), dtype=np.float64)
        segs = segs.reshape(-1, 4).astype(np.float64)
        length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
        return segs[np.argsort(-length)][: self.max_segments]

    def _best_quad(self, lines_a, lines_b, edges, gx, gy) -> np.ndarray | None:
        h, w = edges.shape
        lines = lines_a + lines_b
        ka = len(lines_a)
        p = np.array([ln[0] for ln in lines])  # point on line
        d = np.array([ln[1] for ln in lines])  # unit direction

        # Corners may leave the image, but only by `margin` of its size.
        lo = np.array([-self.margin * w, -self.margin * h])
        hi = np.array([(1 + self.margin) * w - 1, (1 + self.margin) * h - 1])
        profiles = [self._edge_profile(p[i], d[i], lo, hi, edges, gx, gy) for i in range(len(lines))]
        if any(pr is None for pr in profiles):
            return None
        t0 = np.array([pr[0] for pr in profiles])
        n_max = max(len(pr[1]) for pr in profiles)
        # Cumulative hit / visible counts, padded with the last value.
        hits, vis = (np.stack([np.pad(pr[k], (0, n_max - len(pr[k])), mode="edge") for pr in profiles])
                     for k in (1, 2))

        # Intersections of every A line with every B line: p_i + t d_i = p_j + s d_j.
        ia, jb = np.meshgrid(np.arange(ka), np.arange(ka, len(lines)), indexing="ij")
        da, db = d[ia], d[jb]
        diff = p[jb] - p[ia]
        den = _cross(da, db)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_a = _cross(diff, db) / den  # position along the A line
            t_b = _cross(diff, da) / den  # position along the B line
        corner = p[ia] + t_a[..., None] * da
        inside = (np.abs(den) > 1e-3) & np.all((corner >= lo) & (corner <= hi), axis=-1)

        pa = np.array(list(combinations(range(ka), 2)))
        pb = np.array(list(combinations(range(len(lines) - ka), 2)))
        i1, i2 = pa[:, 0][:, None], pa[:, 1][:, None]
        j1, j2 = pb[:, 0][None, :], pb[:, 1][None, :]

        # Corner cycle: (i1,j1) -> (i1,j2) -> (i2,j2) -> (i2,j1).
        quads = np.stack([corner[i1, j1], corner[i1, j2], corner[i2, j2], corner[i2, j1]], axis=-2)
        valid = inside[i1, j1] & inside[i1, j2] & inside[i2, j2] & inside[i2, j1]

        # Each side lies on one line, between its intersections with two others.
        sides = [
            (i1, t_a[i1, j1], t_a[i1, j2]),
            (j2 + ka, t_b[i1, j2], t_b[i2, j2]),
            (i2, t_a[i2, j2], t_a[i2, j1]),
            (j1 + ka, t_b[i2, j1], t_b[i1, j1]),
        ]
        side_hits, side_vis, side_len = [], [], []
        for line_idx, ta, tb in sides:
            line_idx = np.broadcast_to(line_idx, valid.shape)
            start = np.nan_to_num(np.minimum(ta, tb) - t0[line_idx])
            stop = np.nan_to_num(np.maximum(ta, tb) - t0[line_idx])
            a = np.clip(np.round(start).astype(int), 0, n_max - 1)
            b = np.clip(np.round(stop).astype(int), 0, n_max - 1)
            side_hits.append(hits[line_idx, b] - hits[line_idx, a])
            side_vis.append(vis[line_idx, b] - vis[line_idx, a])
            side_len.append(np.maximum(b - a, 1))
        side_hits, side_vis, side_len = (np.stack(x, axis=-1).astype(np.float64)
                                         for x in (side_hits, side_vis, side_len))

        # Each side must be partly visible and backed by edges where it is visible.
        valid &= np.all(side_vis >= 0.25 * side_len, axis=-1)
        valid &= np.all(side_hits >= self.min_side_support * np.maximum(side_vis, 1), axis=-1)

        # Convexity and corner angles. A crossed (bow-tie) quad fails convexity.
        edge_vec = np.roll(quads, -1, axis=-2) - quads
        turn = _cross(edge_vec, np.roll(edge_vec, -1, axis=-2))
        valid &= np.all(turn > 0, axis=-1) | np.all(turn < 0, axis=-1)
        prev_vec = -np.roll(edge_vec, 1, axis=-2)
        norms = np.linalg.norm(edge_vec, axis=-1) * np.linalg.norm(prev_vec, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            cos_angle = np.abs(np.sum(edge_vec * prev_vec, axis=-1) / norms)
        cos_angle = np.nan_to_num(cos_angle, nan=1.0)
        valid &= np.all(cos_angle <= np.cos(np.deg2rad(self.min_angle)), axis=-1)

        x, y = quads[..., 0], quads[..., 1]
        area = 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=-1) - np.roll(x, -1, axis=-1) * y, axis=-1))
        area_frac = area / (h * w)
        valid &= area_frac >= self.min_area_frac
        if not valid.any():
            return None

        # Side pixels outside the image count as a fraction of a miss: they
        # cannot be checked, but a quad that is mostly outside should not win.
        total_hits = side_hits.sum(-1)
        total_vis = side_vis.sum(-1)
        outside = side_len.sum(-1) - total_vis
        support = total_hits / (total_vis + self.outside_weight * outside)
        score = (support * area_frac ** self.area_weight
                 * (1.0 - self.angle_weight * cos_angle.mean(-1)))
        score = np.where(valid, score, -np.inf)
        best = np.unravel_index(np.argmax(score), score.shape)
        return quads[best].astype(np.float32)

    def _edge_profile(self, p, d, lo, hi, edges, gx, gy):
        """Sample a line inside the box [lo, hi] at 1 px steps.

        Returns the parameter of the first sample and cumulative counts (with a
        leading zero) of samples that hit an edge and of samples inside the image.
        """
        t_min, t_max = -np.inf, np.inf
        for k in range(2):
            if abs(d[k]) < 1e-9:
                if not lo[k] <= p[k] <= hi[k]:
                    return None
                continue
            t1, t2 = (lo[k] - p[k]) / d[k], (hi[k] - p[k]) / d[k]
            t_min, t_max = max(t_min, min(t1, t2)), min(t_max, max(t1, t2))
        if t_max <= t_min:
            return None

        h, w = edges.shape
        t0 = np.floor(t_min)
        t = t0 + np.arange(int(np.ceil(t_max) - t0) + 1)
        pts = p + t[:, None] * d
        normal = np.array([-d[1], d[0]])

        # An edge pixel within edge_tol of the line counts if its gradient is
        # roughly perpendicular to the line (text and texture often are not).
        offsets = np.arange(-self.edge_tol, self.edge_tol + 1)
        q = np.round(pts[:, None, :] + offsets[None, :, None] * normal).astype(int)
        qx, qy = q[..., 0], q[..., 1]
        in_img = (qx >= 0) & (qx < w) & (qy >= 0) & (qy < h)
        qx, qy = np.clip(qx, 0, w - 1), np.clip(qy, 0, h - 1)
        g_x, g_y = gx[qy, qx], gy[qy, qx]
        along_normal = np.abs(g_x * normal[0] + g_y * normal[1])
        aligned = along_normal >= np.cos(np.deg2rad(self.orient_tol)) * np.hypot(g_x, g_y)
        hit = np.any(in_img & (edges[qy, qx] > 0) & aligned, axis=1)

        c = np.round(pts).astype(int)
        visible = (c[:, 0] >= 0) & (c[:, 0] < w) & (c[:, 1] >= 0) & (c[:, 1] < h)
        return t0, np.concatenate([[0], np.cumsum(hit)]), np.concatenate([[0], np.cumsum(visible)])


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def segment_angles(segments: np.ndarray) -> np.ndarray:
    """Direction of each segment in [0, pi)."""
    return np.mod(np.arctan2(segments[:, 3] - segments[:, 1], segments[:, 2] - segments[:, 0]), np.pi)


def split_orientations(segments: np.ndarray, iters: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Split segments into two orientation families (boolean masks).

    Length-weighted 2-means on the doubled angle, so that 0 and 180 degrees
    are the same direction. It starts from the strongest direction and its
    perpendicular, and the two centers are free to move closer together,
    which happens for a page under strong perspective.
    """
    theta = segment_angles(segments)
    length = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
    v = np.stack([np.cos(2 * theta), np.sin(2 * theta)], axis=1)

    hist, bin_edges = np.histogram(theta, bins=36, range=(0, np.pi), weights=length)
    hist = hist + 0.5 * (np.roll(hist, 1) + np.roll(hist, -1))  # circular smoothing
    peak = 0.5 * (bin_edges[np.argmax(hist)] + bin_edges[np.argmax(hist) + 1])
    centers = np.array([[np.cos(2 * peak), np.sin(2 * peak)], [-np.cos(2 * peak), -np.sin(2 * peak)]])

    in_a = v @ centers[0] >= v @ centers[1]
    for _ in range(iters):
        new_centers = centers.copy()
        for k, mask in enumerate((in_a, ~in_a)):
            if mask.any():
                m = (v[mask] * length[mask, None]).sum(0)
                if np.linalg.norm(m) > 1e-9:
                    new_centers[k] = m / np.linalg.norm(m)
        centers = new_centers
        new_in_a = v @ centers[0] >= v @ centers[1]
        if np.array_equal(new_in_a, in_a):
            break
        in_a = new_in_a
    return in_a, ~in_a


def merge_segments(segments: np.ndarray, angle_tol: float, offset_tol: float) -> list[tuple]:
    """Merge near-duplicate segments into lines, strongest first.

    Two segments are duplicates if their directions differ by less than
    angle_tol degrees and the midpoint of the shorter one is within
    offset_tol pixels of the longer one's line. Each line is (point, unit
    direction, strength), fitted to the endpoints of its segments; the
    strength is the length of the line covered by them.
    """
    if len(segments) == 0:
        return []
    length = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
    order = np.argsort(-length)
    segments, length = segments[order], length[order]
    theta = segment_angles(segments)
    mid = 0.5 * (segments[:, :2] + segments[:, 2:])
    normal = np.stack([-np.sin(theta), np.cos(theta)], axis=1)

    dtheta = np.abs(theta[:, None] - theta[None, :])
    dtheta = np.minimum(dtheta, np.pi - dtheta)
    # dist[i, j]: distance from the midpoint of j to the line through segment i.
    dist = np.abs(np.einsum("ik,ijk->ij", normal, mid[None, :, :] - mid[:, None, :]))
    duplicate = (dtheta < np.deg2rad(angle_tol)) & (dist < offset_tol)

    assigned = np.zeros(len(segments), dtype=bool)
    lines = []
    for i in range(len(segments)):
        if assigned[i]:
            continue
        members = duplicate[i] & ~assigned
        members[i] = True
        assigned |= members

        pts = segments[members].reshape(-1, 2)
        wts = np.repeat(length[members], 2)
        center = np.average(pts, axis=0, weights=wts)
        cov = np.cov((pts - center).T, aweights=wts)
        direction = np.linalg.eigh(cov)[1][:, -1]
        direction /= np.linalg.norm(direction)
        # Strength is the length of the line covered by its segments. Summing
        # lengths would count both edges of a thin dark rule (a table line, an
        # underline) and let it outrank a page border.
        t = ((pts - center) @ direction).reshape(-1, 2)
        lines.append((center, direction, _covered_length(np.sort(t, axis=1))))

    lines.sort(key=lambda ln: -ln[2])
    return lines


def _covered_length(intervals: np.ndarray) -> float:
    total, end = 0.0, -np.inf
    for a, b in intervals[np.argsort(intervals[:, 0])]:
        if b > end:
            total += b - max(a, end)
            end = b
    return float(total)
