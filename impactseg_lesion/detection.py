"""Whole-volume lesion detection and segmentation (the detector, or any IMPACT-Seg-Lesion network without prompts).

Inference: sliding blocks of the training size (BLOCK_ZYX, 64 x 160 x 160 voxels = 128 x 240 x 240 mm) overlapping by
half, each weighted by a Gaussian that favours its centre (sigma = 1/8 of the block, as nnU-Net); a sequence out of
view over more than half of a block is absent for that block; outside the volume, the per-modality background value.
Several networks are averaged (an ensemble); flip=True adds the left-right mirrored pass. The result is a lesion-centre
heat probability and a lesion probability, (Z, Y, X) on the network grid.

Candidates (mode):
- "heat": local maxima of the heat over a CAND_MM window, at least MIN_SCORE, then a greedy CAND_MM suppression, at most
  MAX_CANDIDATES; the score is the heat at the maximum;
- "seg": one candidate per connected component (26-connected) of lesion probability >= SEG_THRESHOLD, at its most
  probable voxel, scored by that probability;
- "union" (the default, best on validation): both, scored by max(heat, lesion probability) at the point, then the same
  suppression and cap.
"""
import math

import numpy as np
import torch
from scipy import ndimage

from .preprocessing import BACKGROUND, S_MAX, SPACING_ZYX, Volume

BLOCK_ZYX = (64, 160, 160)
CAND_MM = 10.0
MIN_SCORE = 0.05
MAX_CANDIDATES = 100
SEG_THRESHOLD = 0.5
MODES = ("heat", "seg", "union")


def _starts(n: int, p: int, step: float) -> list[int]:
    if n <= p:
        return [0]
    k = int(math.ceil((n - p) / (p * step))) + 1
    return sorted({int(round(v)) for v in np.linspace(0, n - p, k)})


def gaussian(size) -> torch.Tensor:
    axes = [torch.exp(-0.5 * ((torch.arange(n) - (n - 1) / 2) / (n / 8)) ** 2) for n in size]
    w = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    return (w / w.max()).clamp(min=1e-3)


def autocast(device: torch.device):
    """Mixed precision on CUDA (as the validation of the training), full precision elsewhere."""
    return torch.autocast("cuda", enabled=device.type == "cuda")


@torch.inference_mode()
def infer(volume: Volume, nets, device=None, flip: bool = False, size=BLOCK_ZYX, step: float = 0.5,
          batch: int = 2, progress=None) -> tuple[np.ndarray, np.ndarray]:
    """(heat, lesion probability), float32 (Z, Y, X), averaged over the networks and the mirror."""
    nets = nets if isinstance(nets, (list, tuple)) else [nets]
    device = torch.device(device) if device is not None else next(nets[0].parameters()).device
    s = len(volume.modalities)
    nz, ny, nx = volume.shape
    shape = tuple(max(n, p) for n, p in zip((nz, ny, nx), size))
    padded = np.empty((s,) + shape, np.float32)
    for i, m in enumerate(volume.modalities):
        padded[i] = BACKGROUND.get(m, float(volume.images[i].min()))
        padded[i, :nz, :ny, :nx] = volume.images[i]
    view = None
    if volume.in_view is not None:
        view = np.zeros((s,) + shape, bool)
        view[:, :nz, :ny, :nx] = volume.in_view
    corners = [(z, y, x) for z in _starts(shape[0], size[0], step) for y in _starts(shape[1], size[1], step)
               for x in _starts(shape[2], size[2], step)]
    w = gaussian(size).to(device)
    acc_h = torch.zeros(shape, device=device)
    acc_p = torch.zeros(shape, device=device)
    acc_w = torch.zeros(shape, device=device)
    for b0 in range(0, len(corners), batch):
        group = corners[b0:b0 + batch]
        x = np.zeros((len(group), S_MAX) + tuple(size), np.float32)
        pres = np.zeros((len(group), S_MAX), np.float32)
        for j, (z, y, xx) in enumerate(group):
            box = (slice(z, z + size[0]), slice(y, y + size[1]), slice(xx, xx + size[2]))
            pres[j, :s] = 1.0
            if view is not None:
                for i in range(s):
                    if view[(i, *box)].mean() < 0.5:
                        pres[j, i] = 0.0
                if not pres[j, :s].any():
                    pres[j, :s] = 1.0
            for i in range(s):
                if pres[j, i]:
                    x[j, i] = padded[(i, *box)]
        xt, pt = torch.from_numpy(x).to(device), torch.from_numpy(pres).to(device)
        h_sum = torch.zeros((len(group),) + tuple(size), device=device)
        p_sum = torch.zeros_like(h_sum)
        passes = 0
        for net in nets:
            for mirrored in ((False, True) if flip else (False,)):
                inp = torch.flip(xt, dims=[-1]) if mirrored else xt
                with autocast(device):
                    out = net(inp, pt)[:, :3].float()
                if mirrored:
                    out = torch.flip(out, dims=[-1])
                h_sum += torch.sigmoid(out[:, 2])
                p_sum += torch.softmax(out[:, :2], 1)[:, 1]
                passes += 1
        for j, (z, y, xx) in enumerate(group):
            box = (slice(z, z + size[0]), slice(y, y + size[1]), slice(xx, xx + size[2]))
            acc_h[box] += h_sum[j] / passes * w
            acc_p[box] += p_sum[j] / passes * w
            acc_w[box] += w
        if progress is not None:
            progress(min(b0 + batch, len(corners)), len(corners))
    heat = (acc_h / acc_w)[:nz, :ny, :nx].cpu().numpy()
    prob = (acc_p / acc_w)[:nz, :ny, :nx].cpu().numpy()
    return heat, prob


def suppress(points):
    """Greedy CAND_MM suppression of [(score, z, y, x)], strongest first, at most MAX_CANDIDATES."""
    kept, sp = [], np.array(SPACING_ZYX)
    where = np.empty((MAX_CANDIDATES, 3))
    for score, *p in sorted(points, key=lambda q: -q[0]):
        p = np.array(p)
        if kept and (((where[:len(kept)] - p) * sp) ** 2).sum(1).min() < CAND_MM ** 2:
            continue
        where[len(kept)] = p
        kept.append((float(score), *map(int, p)))
        if len(kept) >= MAX_CANDIDATES:
            break
    return kept


def heat_candidates(heat: np.ndarray):
    """[(score, z, y, x)] local maxima of the heat, strongest first, CAND_MM apart."""
    size = tuple(max(3, 2 * int(round(CAND_MM / 2 / sp)) + 1) for sp in SPACING_ZYX)
    peaks = (heat == ndimage.maximum_filter(heat, size=size)) & (heat >= MIN_SCORE)
    zz, yy, xx = np.nonzero(peaks)
    return suppress([(float(heat[z, y, x]), z, y, x) for z, y, x in zip(zz, yy, xx)])


def peaks(prob: np.ndarray, comp: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(peak voxel (n, 3), peak probability (n,)) of components 1..n of comp: each one's most probable voxel, ties to
    the first in C order (ndimage.maximum_position sorts the whole volume and breaks ties by that unstable sort)."""
    flat = np.flatnonzero(comp)
    labs, vals = comp.ravel()[flat], prob.ravel()[flat]
    order = np.lexsort((flat, -vals, labs))
    first = order[np.r_[0, np.flatnonzero(np.diff(labs[order])) + 1]]
    assert len(first) == n
    return np.stack(np.unravel_index(flat[first], comp.shape), 1), vals[first]


def components(prob: np.ndarray, threshold: float = SEG_THRESHOLD) -> tuple[np.ndarray, int]:
    """26-connected components of prob >= threshold."""
    return ndimage.label(prob >= threshold, structure=np.ones((3, 3, 3), bool))


def seg_candidates(prob: np.ndarray, comp=None):
    """[(score, z, y, x)] one per connected component of prob >= SEG_THRESHOLD, at its most probable voxel; comp: those
    components (components(prob)) when already computed."""
    comp, n = components(prob) if comp is None else comp
    if not n:
        return []
    where, score = peaks(prob, comp, n)
    points = [(float(v), *map(int, p)) for p, v in zip(where, score)]
    return sorted(points, key=lambda q: -q[0])[:MAX_CANDIDATES]


def candidates(heat: np.ndarray, prob: np.ndarray, mode: str = "union", comp=None):
    """[(score, z, y, x)] lesion candidates, strongest first (module docstring); comp: components(prob) when already
    computed."""
    if mode == "heat":
        return heat_candidates(heat)
    if mode == "seg":
        return seg_candidates(prob, comp)
    if mode != "union":
        raise ValueError(f"mode {mode!r}: one of {MODES}")
    points = heat_candidates(heat) + seg_candidates(prob, comp)
    return suppress([(max(float(heat[z, y, x]), float(prob[z, y, x])), z, y, x) for _, z, y, x in points])


def lesions(prob: np.ndarray, threshold: float = SEG_THRESHOLD, comp=None) -> tuple[np.ndarray, list[dict]]:
    """(instance labels (Z, Y, X), uint16, uint32 beyond 65535 instances; one dict per instance: id, voxels, volume_ml,
    peak probability and its voxel) of the lesion probability's connected components (26-connected) at threshold;
    comp: components(prob, threshold) when already computed."""
    comp, n = components(prob, threshold) if comp is None else comp
    dtype = np.uint16 if n <= np.iinfo(np.uint16).max else np.uint32
    if not n:
        return comp.astype(dtype), []
    counts = np.bincount(comp.ravel(), minlength=n + 1)[1:]
    where, score = peaks(prob, comp, n)
    voxel_ml = float(np.prod(SPACING_ZYX)) / 1000.0
    info = [{"id": i, "voxels": int(c), "volume_ml": round(float(c) * voxel_ml, 3), "peak": round(float(v), 4),
             "peak_zyx": [int(x) for x in p]} for i, c, p, v in zip(range(1, n + 1), counts, where, score)]
    return comp.astype(dtype), info
