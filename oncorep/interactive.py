"""Interactive segmentation of one lesion: a session of prompts and predictions on one block of the volume.

    session = InteractiveSession(volume, net)          # net: an interactive network (prompt channels)
    session.add_click((z, y, x))                       # or set_lassos / set_box / add_scribble
    pred = session.predict()                           # lesion probability and mask on the block
    session.add_click((z2, y2, x2), positive=False)    # a correction
    pred = session.predict()                           # the previous mask is now a prompt too
    session.mask                                       # (Z, Y, X) bool over the whole volume

The block follows the training rule: centred on the extent of the prompts (the three lassos' box, the box, the click,
the scribble's extent) plus CROP_MARGIN_MM on each side, its size the smallest of BLOCKS that holds it (a click alone
gives the smallest block: the network does not know the lesion's size beforehand). The images of the block are encoded
once; each predict() decodes them with the current prompts. A prompt outside the block, later, moves the block (the
new one also holds the current mask) and the images are encoded again.
Prompts accumulate as in the training sessions; after each predict() the mask (prediction > 0.5) becomes the
"previous" prompt of the next one (set_mask() replaces it, e.g. by a mask the user edited). With lassos, the mask keeps
the user's decisions on the drawn planes (prompts.respect_lassos) unless respect_lassos=False.
A network with fewer prompt channels than prompts.PROMPT_CHANNELS reads the first ones only (an early network with 6:
no scribbles).
"""
import math
from dataclasses import dataclass

import numpy as np
import torch

from . import prompts
from .detection import autocast
from .model import FusionUNet
from .preprocessing import SPACING_ZYX, Volume, crop3d, image_block

BLOCKS = ((64, 160, 160), (96, 192, 192), (128, 256, 256))
CROP_MARGIN_MM = 20.0


def block_for(needed, multiple: int = 32) -> tuple[int, int, int]:
    """The smallest of BLOCKS that holds `needed` voxels, else `needed` rounded up to multiples of `multiple`."""
    for size in BLOCKS:
        if all(n <= s for n, s in zip(needed, size)):
            return size
    return tuple(int(math.ceil(n / multiple) * multiple) for n in needed)


def gesture_block(lo, hi, multiple: int = 32) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """(corner, size) of the block for prompts spanning voxels [lo, hi): centred on them, CROP_MARGIN_MM around, the
    prompts kept inside (one voxel from the edges) when they fit."""
    lo, hi = np.asarray(lo), np.asarray(hi)
    m = np.ceil(CROP_MARGIN_MM / np.array(SPACING_ZYX)).astype(int)
    size = np.array(block_for(tuple(hi - lo + 2 * m), multiple))
    corner = (lo + hi) // 2 - size // 2
    low, high = hi - size + 1, lo - 1
    corner = np.where(low <= high, np.clip(corner, low, np.maximum(low, high)), corner)
    return tuple(int(v) for v in corner), tuple(int(v) for v in size)


@dataclass
class Prediction:
    corner: tuple[int, int, int]  # of the block in the volume
    probability: np.ndarray  # (z, y, x) of the block, float32
    mask: np.ndarray  # (z, y, x) of the block, bool (after respect_lassos when there are lassos)


class InteractiveSession:
    def __init__(self, volume: Volume, net: FusionUNet, device=None, respect_lassos: bool = True) -> None:
        if net.prompt_channels == 0:
            raise ValueError("this network has no prompt channels: it is a detector (use detection.infer)")
        self.volume, self.net = volume, net
        self.device = torch.device(device) if device is not None else next(net.parameters()).device
        self.respect = respect_lassos
        self.reset()

    # --- prompts (voxel coordinates (z, y, x) of the network grid) ---

    def reset(self) -> None:
        """Forget the prompts, the mask and the block."""
        self.lasso: prompts.LassoPrompt | None = None
        self.positives, self.negatives = [], []
        self.box: tuple[np.ndarray, np.ndarray] | None = None
        self.scribbles, self.negative_scribbles = [], []
        self.mask = np.zeros(self.volume.shape, bool)
        self.corner = self.size = None
        self._skips = None
        self.last: Prediction | None = None

    def _check(self, voxels) -> np.ndarray:
        v = np.rint(np.asarray(voxels, float)).astype(int).reshape(-1, 3)
        if not ((v >= 0) & (v < np.array(self.volume.shape))).all():
            raise ValueError(f"prompt voxel outside the volume {self.volume.shape}")
        return v

    def set_lassos(self, lasso: prompts.LassoPrompt) -> None:
        self._check(lasso.point)
        self.lasso = lasso

    def add_click(self, zyx, positive: bool = True) -> None:
        (self.positives if positive else self.negatives).append(self._check(zyx)[0])

    def set_box(self, lo, hi) -> None:
        """A box [lo, hi) in voxels; a 2D box drawn on one axial slice z has lo[0] = z, hi[0] = z + 1. The part
        outside the volume is dropped."""
        lo, hi = np.asarray(lo, int), np.asarray(hi, int)
        if (hi <= lo).any():
            raise ValueError("box: hi must exceed lo on every axis")
        lo, hi = np.maximum(lo, 0), np.minimum(hi, self.volume.shape)
        if (hi <= lo).any():
            raise ValueError(f"box outside the volume {self.volume.shape}")
        self.box = (lo, hi)

    def add_scribble(self, voxels, positive: bool = True) -> None:
        """A stroke: (N, 3) voxels, or the vertices of a polyline (joined voxel by voxel)."""
        if self.net.prompt_channels <= prompts.PROMPT_CHANNELS.index("scribble_negative"):
            raise ValueError("this network has no scribble channels")
        v = prompts.polyline_pixels(self._check(voxels))
        (self.scribbles if positive else self.negative_scribbles).append(v)

    def set_mask(self, mask: np.ndarray) -> None:
        """Replace the previous mask (bool (Z, Y, X) over the volume)."""
        if mask.shape != self.volume.shape:
            raise ValueError(f"mask shape {mask.shape}, volume {self.volume.shape}")
        self.mask = np.asarray(mask, bool).copy()

    # --- inference ---

    def extent(self, with_mask: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
        """[lo, hi) voxel bounds of the prompts (and of the mask), None without prompts."""
        boxes = []
        if self.lasso is not None:
            boxes.append(prompts.lasso_bounds(self.lasso))
        r = np.ceil(prompts.CLICK_RADIUS_MM / np.array(SPACING_ZYX)).astype(int)
        boxes += [(c - r, c + r + 1) for c in self.positives + self.negatives]
        if self.box is not None:
            boxes.append(self.box)
        boxes += [(s.min(0), s.max(0) + 1) for s in self.scribbles + self.negative_scribbles]
        if with_mask and self.mask.any():
            idx = np.argwhere(self.mask)
            boxes.append((idx.min(0), idx.max(0) + 1))
        if not boxes:
            return None
        lo = np.min([b[0] for b in boxes], axis=0)
        hi = np.max([b[1] for b in boxes], axis=0)
        return np.maximum(lo, 0), np.minimum(hi, self.volume.shape)

    def _inside(self, lo, hi) -> bool:
        c, s = np.asarray(self.corner), np.asarray(self.size)
        return bool((lo >= c).all() and (hi <= c + s).all())

    @torch.inference_mode()
    def _encode(self, corner, size) -> None:
        images, present = image_block(self.volume, corner, size)
        x = torch.from_numpy(images)[None].to(self.device)
        p = torch.from_numpy(present)[None].to(self.device)
        with autocast(self.device):
            self._skips = self.net.encode(x, p)
        self.corner, self.size = corner, size

    def channels(self) -> np.ndarray:
        """The prompt maps of the current block (net.prompt_channels, *size)."""
        corner, size = np.asarray(self.corner), self.size
        lasso = prompts.crop_lasso(self.lasso, corner, size) if self.lasso is not None else None
        box = None
        if self.box is not None:
            lo, hi = np.maximum(self.box[0] - corner, 0), np.minimum(self.box[1] - corner, size)
            box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi)) if (hi > lo).all() else None
        previous = crop3d(self.mask, tuple(corner), size, False).astype(np.float32) if self.mask.any() else None
        return prompts.prompt_channels(
            size, lasso, positives=[c - corner for c in self.positives], negatives=[c - corner for c in self.negatives],
            box=box, previous=previous, scribbles=[s - corner for s in self.scribbles],
            negative_scribbles=[s - corner for s in self.negative_scribbles], n=self.net.prompt_channels)

    @torch.inference_mode()
    def predict(self) -> Prediction:
        ext = self.extent()
        if ext is None:
            raise ValueError("no prompt: add lassos, a click, a box or a scribble first")
        if self._skips is None or not self._inside(*ext):
            lo, hi = self.extent(with_mask=True)
            self._encode(*gesture_block(lo, hi, self.net.multiple))
        c = torch.from_numpy(self.channels())[None].to(self.device)
        with autocast(self.device):
            out = self.net.decode(self._skips, c)[:, :2].float()
        prob = torch.softmax(out, 1)[0, 1].cpu().numpy()
        seg = prob > 0.5
        if self.lasso is not None and self.respect:
            seg = prompts.respect_lassos(seg, prompts.crop_lasso(self.lasso, self.corner, self.size))
        self.mask[:] = False
        dst = tuple(slice(max(c0, 0), min(c0 + s, n)) for c0, s, n in zip(self.corner, self.size, self.volume.shape))
        src = tuple(slice(d.start - c0, d.stop - c0) for d, c0 in zip(dst, self.corner))
        self.mask[dst] = seg[src]
        self.last = Prediction(tuple(self.corner), prob, seg)
        return self.last

    def probability(self) -> np.ndarray:
        """The last lesion probability over the whole volume (0 outside the block)."""
        out = np.zeros(self.volume.shape, np.float32)
        if self.last is not None:
            dst = tuple(slice(max(c0, 0), min(c0 + s, n))
                        for c0, s, n in zip(self.corner, self.size, self.volume.shape))
            src = tuple(slice(d.start - c0, d.stop - c0) for d, c0 in zip(dst, self.corner))
            out[dst] = self.last.probability[src]
        return out
