"""User prompts and the network's prompt channels.

- LASSOS: three closed contours on orthogonal planes through one point of the lesion (axial: z fixed, coronal: y fixed,
  sagittal: x fixed). The contract: within a TOLERANCE of each lasso's contour (20 % of the cross-section's equivalent
  diameter, 2-6 mm) the lasso is imprecise and the network snaps it onto the lesion's edge; beyond it, the lasso is the
  user's decision and is kept (respect_lassos enforces it on a prediction).
- CLICKS, positive or negative: balls of CLICK_RADIUS_MM.
- BOX: 2D on one axial slice, or 3D.
- SCRIBBLES, positive or negative: one-voxel strokes (polylines joined voxel by voxel).
- the PREVIOUS MASK: the last prediction, or a mask the user edited.

PROMPT_CHANNELS is the order of the network's channels (a network with fewer reads the first ones).
Coordinates are (z, y, x) voxels of the network grid (preprocessing.Volume); the planes' pixel spacing is the grid's:
axial (Y, X) 1.5 x 1.5 mm, coronal (Z, X) and sagittal (Z, Y) 2 x 1.5 mm.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .preprocessing import SPACING_ZYX

PROMPT_CHANNELS = ("lasso", "lasso_valid", "point", "box", "negative", "previous", "scribble", "scribble_negative")
PLANES = ("axial", "coronal", "sagittal")  # the fixed axis is 0, 1, 2
CLICK_RADIUS_MM = 2.0
TOLERANCE_FRACTION, TOLERANCE_MIN_MM, TOLERANCE_MAX_MM = 0.2, 2.0, 6.0


@dataclass
class LassoPrompt:
    point: tuple[int, int, int]  # (z, y, x) where the three planes cross
    masks: dict[str, np.ndarray]  # axial (Y, X), coronal (Z, X), sagittal (Z, Y), bool, over the whole grid


def plane_spacing(axis: int) -> tuple[float, float]:
    return tuple(s for i, s in enumerate(SPACING_ZYX) if i != axis)


def plane_shape(shape, axis: int) -> tuple[int, int]:
    return tuple(int(n) for i, n in enumerate(shape) if i != axis)


def depth(m: np.ndarray, sp) -> np.ndarray:
    """Distance in mm of each pixel of m to its border, 0 outside."""
    inner = tuple(slice(1, -1) for _ in m.shape)
    return ndimage.distance_transform_edt(np.pad(m, 1), sampling=sp)[inner]


def equivalent_radius_mm(m: np.ndarray, sp) -> float:
    return float(np.sqrt(m.sum() * sp[0] * sp[1] / np.pi))


def tolerance_mm(m: np.ndarray, sp) -> float:
    """How far a lasso may stray from a contour and still count as imprecision."""
    return float(np.clip(TOLERANCE_FRACTION * 2 * equivalent_radius_mm(m, sp), TOLERANCE_MIN_MM, TOLERANCE_MAX_MM))


def contour_band(m: np.ndarray, tol_mm: float, sp) -> np.ndarray:
    """Pixels within tol_mm of the contour of m, on either side."""
    if not m.any():
        return np.zeros_like(m)
    return (~m & (ndimage.distance_transform_edt(~m, sampling=sp) <= tol_mm)) | (m & (depth(m, sp) <= tol_mm))


def decided_planes(prompt: LassoPrompt):
    """(axis, index, lasso, pixels beyond the tolerance of its contour) for each drawn plane."""
    for axis, name in enumerate(PLANES):
        sp, m = plane_spacing(axis), prompt.masks[name]
        yield axis, prompt.point[axis], m, ~contour_band(m, tolerance_mm(m, sp), sp)


def respect_lassos(seg: np.ndarray, prompt: LassoPrompt) -> np.ndarray:
    """The boolean (Z, Y, X) prediction with, on each drawn plane, the lasso beyond the tolerance of its contour."""
    out = seg.copy()
    for axis, index, m, decided in decided_planes(prompt):
        if not 0 <= index < out.shape[axis]:
            continue
        sl = [slice(None)] * 3
        sl[axis] = index
        plane = out[tuple(sl)]
        plane[decided] = m[decided]
    return out


def lasso_volumes(shape, prompt: LassoPrompt) -> tuple[np.ndarray, np.ndarray]:
    """(lasso, validity) float32 (Z, Y, X): the masks written on their planes, and 1 on the three planes."""
    lasso = np.zeros(shape, np.float32)
    valid = np.zeros(shape, np.float32)
    z, y, x = prompt.point
    valid[z], valid[:, y], valid[:, :, x] = 1.0, 1.0, 1.0
    lasso[z] = np.maximum(lasso[z], prompt.masks["axial"])
    lasso[:, y] = np.maximum(lasso[:, y], prompt.masks["coronal"])
    lasso[:, :, x] = np.maximum(lasso[:, :, x], prompt.masks["sagittal"])
    return lasso, valid


def polygon_mask(shape2d, polygon) -> np.ndarray:
    """(H, W) bool: the pixels whose centre lies inside the closed polygon [(row, col), ...] (even-odd rule), plus
    the pixels its outline goes through."""
    poly = np.asarray(polygon, float).reshape(-1, 2)
    h, w = shape2d
    rr, cc = np.mgrid[0:h, 0:w]
    inside = np.zeros((h, w), bool)
    if len(poly) >= 3:
        r0, c0 = poly[:, 0], poly[:, 1]
        r1, c1 = np.roll(r0, -1), np.roll(c0, -1)
        for a0, b0, a1, b1 in zip(r0, c0, r1, c1):
            if a0 == a1:
                continue
            cross = ((a0 > rr) != (a1 > rr)) & (cc < (b1 - b0) * (rr - a0) / (a1 - a0) + b0)
            inside ^= cross
    closed = np.vstack([poly, poly[:1]]) if len(poly) > 2 else poly
    for p in polyline_pixels(closed):
        if 0 <= p[0] < h and 0 <= p[1] < w:
            inside[p[0], p[1]] = True
    return inside


def polyline_pixels(points) -> np.ndarray:
    """(N, d) integer pixels (voxels) along the polyline through `points` (d = 2 or 3), one step at most apart."""
    pts = np.asarray(points, float)
    if len(pts) == 1:
        return np.rint(pts).astype(int)
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = int(np.ceil(np.abs(b - a).max())) + 1
        out.append(np.rint(a + (b - a) * np.linspace(0, 1, n)[:, None]).astype(int))
    v = np.concatenate(out)
    keep = np.ones(len(v), bool)
    keep[1:] = (np.diff(v, axis=0) != 0).any(1)
    return v[keep]


def lasso_from_polygons(shape, point, polygons: dict) -> LassoPrompt:
    """A LassoPrompt from three closed polygons, one per plane: polygons[name] = (N, 3) vertices (z, y, x) of the
    network grid (continuous); each is projected onto its plane through `point` (the coordinate along the plane's
    fixed axis is ignored)."""
    point = tuple(int(round(v)) for v in point)
    if not all(0 <= p < n for p, n in zip(point, shape)):
        raise ValueError(f"lasso point {point} outside the volume {tuple(shape)}")
    masks = {}
    for axis, name in enumerate(PLANES):
        if name not in polygons:
            raise ValueError(f"lassos: the {name} polygon is missing (all three planes are needed)")
        v = np.delete(np.asarray(polygons[name], float).reshape(-1, 3), axis, axis=1)
        masks[name] = polygon_mask(plane_shape(shape, axis), v)
    return LassoPrompt(point, masks)


def lasso_from_masks(point, axial: np.ndarray, coronal: np.ndarray, sagittal: np.ndarray) -> LassoPrompt:
    """A LassoPrompt from three filled 2D masks of the network grid: axial (Y, X), coronal (Z, X), sagittal (Z, Y)."""
    return LassoPrompt(tuple(int(v) for v in point), {"axial": np.asarray(axial, bool),
                                                     "coronal": np.asarray(coronal, bool),
                                                     "sagittal": np.asarray(sagittal, bool)})


def lasso_bounds(prompt: LassoPrompt) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) voxel bounds of what the three lassos hold (each plane gives its two in-plane extents and its own
    index along the third axis); the point alone when nothing is drawn."""
    lo = np.full(3, np.iinfo(np.int64).max)
    hi = np.full(3, np.iinfo(np.int64).min)
    for axis, name in enumerate(PLANES):
        idx = np.argwhere(prompt.masks[name])
        if len(idx):
            full = np.insert(idx, axis, prompt.point[axis], axis=1)
            lo, hi = np.minimum(lo, full.min(0)), np.maximum(hi, full.max(0) + 1)
    if (hi <= lo).any():
        lo = np.array(prompt.point)
        hi = lo + 1
    return lo, hi


def crop_lasso(prompt: LassoPrompt, corner, size) -> LassoPrompt:
    """The prompt on a block of `size` at `corner` (point shifted, each plane cropped or padded)."""
    from .preprocessing import crop3d
    corner = np.asarray(corner)
    point = tuple(int(p - c) for p, c in zip(prompt.point, corner))
    masks = {name: crop3d(prompt.masks[name], tuple(int(c) for a, c in enumerate(corner) if a != axis),
                          plane_shape(size, axis), False)
             for axis, name in enumerate(PLANES)}
    return LassoPrompt(point, masks)


def ball(shape, centre, r_mm: float = CLICK_RADIUS_MM) -> np.ndarray:
    d = [(np.arange(n) - c).reshape([-1 if i == a else 1 for i in range(3)]) * s
         for a, (n, c, s) in enumerate(zip(shape, centre, SPACING_ZYX))]
    return sum(x ** 2 for x in d) <= r_mm ** 2


def paint_voxels(channel: np.ndarray, voxels) -> None:
    """Set the (N, 3) voxels that fall inside the (Z, Y, X) channel to 1."""
    v = np.asarray(voxels, int).reshape(-1, 3)
    v = v[((v >= 0) & (v < np.array(channel.shape))).all(1)]
    channel[v[:, 0], v[:, 1], v[:, 2]] = 1.0


def prompt_channels(shape, lasso: LassoPrompt | None = None, positives=(), negatives=(), box=None,
                    previous: np.ndarray | None = None, scribbles=(), negative_scribbles=(),
                    n: int = len(PROMPT_CHANNELS)) -> np.ndarray:
    """(n, Z, Y, X) float32 prompt maps on a block of `shape` (block coordinates); an absent prompt leaves its channel
    at 0. positives, negatives: click centres; box: a tuple of 3 slices; scribbles: (N, 3) voxel arrays."""
    out = np.zeros((len(PROMPT_CHANNELS),) + tuple(shape), np.float32)
    if lasso is not None:
        out[0], out[1] = lasso_volumes(shape, lasso)
    for c in positives:
        out[2][ball(shape, c)] = 1.0
    if box is not None:
        out[3][box] = 1.0
    for c in negatives:
        out[4][ball(shape, c)] = 1.0
    if previous is not None:
        out[5] = previous
    for s in scribbles:
        paint_voxels(out[6], s)
    for s in negative_scribbles:
        paint_voxels(out[7], s)
    if n < len(PROMPT_CHANNELS) and out[n:].any():
        raise ValueError(f"this network has {n} prompt channels: it cannot read {', '.join(PROMPT_CHANNELS[n:])}")
    return out[:n]
