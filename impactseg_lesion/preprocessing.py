"""From NIfTI images to the network's grid and back (the IMPACT-Seg-Lesion preprocessing).

A case is one to S_MAX co-registered sequences (CT, MR or PET; any mix), the first being the reference: its grid is
the output grid, and the others are resampled onto it first. Then, as in training:
- crop to the body (+ MARGIN_MM); the body comes from the CT when the case has one, else from the reference;
- resample to SPACING_XYZ = 1.5 x 1.5 x 2.0 mm on an axis-aligned RAS grid (Gaussian anti-aliasing when downsampling,
  then linear);
- intensities, one rule per modality (the network is never told the modality):
    CT  : HU / 1000, clipped to [-1, 3]
    MR  : clipped to the body's 0.5-99.5 percentiles, then z-score over the body (in view)
    PET : log(1 + SUV)
  quantised to steps of 0.001 (the training data were stored as int16 with that slope);
- field of view: a sequence that does not cover part of the body the reference shows (more than 0.5 % of it) gets an
  in-view mask; the inference treats it as absent in a block where it is out of view over more than half.
Arrays are (Z, Y, X) on the network's grid ("voxel" coordinates below are (z, y, x) indices of that grid); world
coordinates are RAS millimetres, as in NIfTI.
"""
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage

SPACING_XYZ = np.array([1.5, 1.5, 2.0])
SPACING_ZYX = (2.0, 1.5, 1.5)
MARGIN_MM = 6.0
SLOPE = 0.001
S_MAX = 8
MODALITIES = ("CT", "MR", "PET")
BACKGROUND = {"CT": -1.0, "PET": 0.0}  # outside the volume (normalised); MR: the minimum of the block
FOV_MISSING = 0.005  # share of the body a sequence may miss before it gets an in-view mask
RAS2LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


@dataclass
class Volume:
    """A preprocessed case. images (S, Z, Y, X) float32; in_view (S, Z, Y, X) bool or None (all in view); affine maps
    (x, y, z) indices of the network grid to world RAS mm; reference: the reference image (the output grid)."""
    images: np.ndarray
    modalities: list[str]
    affine: np.ndarray
    reference: nib.Nifti1Image
    in_view: np.ndarray | None = None
    names: list[str] = field(default_factory=list)
    normalisation: list[dict] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(n) for n in self.images.shape[1:])

    def world_to_voxel(self, xyz) -> np.ndarray:
        """(..., 3) world RAS mm -> (..., 3) continuous (z, y, x) of the network grid."""
        p = np.asarray(xyz, float)
        v = (np.linalg.inv(self.affine) @ np.c_[p.reshape(-1, 3), np.ones(p.reshape(-1, 3).shape[0])].T)[:3].T
        return v[:, ::-1].reshape(p.shape)

    def voxel_to_world(self, zyx) -> np.ndarray:
        """(..., 3) (z, y, x) of the network grid -> (..., 3) world RAS mm."""
        v = np.asarray(zyx, float)[..., ::-1].reshape(-1, 3)
        return (self.affine @ np.c_[v, np.ones(len(v))].T)[:3].T.reshape(np.shape(zyx))

    def reference_voxel_to_world(self, ijk) -> np.ndarray:
        """(..., 3) voxel indices (i, j, k) of the reference image -> (..., 3) world RAS mm."""
        v = np.asarray(ijk, float).reshape(-1, 3)
        return (self.reference.affine @ np.c_[v, np.ones(len(v))].T)[:3].T.reshape(np.shape(ijk))

    def to_reference(self, array: np.ndarray, order: int = 1, default: float = 0.0) -> np.ndarray:
        """A (Z, Y, X) array of the network grid resampled onto the reference image's grid, (I, J, K)."""
        ref = self.reference
        out = resample(np.asarray(array, np.float32 if order else array.dtype).transpose(2, 1, 0), self.affine,
                       ref.affine, ref.shape[:3], order, default, antialias=False)
        return out

    def save(self, array: np.ndarray, path, order: int = 1, dtype=np.float32) -> None:
        """Write a (Z, Y, X) array of the network grid as a NIfTI on the reference grid."""
        a = self.to_reference(array.astype(np.float32) if order else array, order)
        if np.issubdtype(np.dtype(dtype), np.integer) and order:
            a = np.rint(a)
        img = nib.Nifti1Image(a.astype(dtype), self.reference.affine)
        img.set_data_dtype(dtype)
        img.header.set_xyzt_units("mm")
        nib.save(img, str(path))


def to_sitk(a: np.ndarray, affine: np.ndarray) -> sitk.Image:
    """An (x, y, z) array with its RAS affine as a SimpleITK image."""
    s = sitk.GetImageFromArray(np.ascontiguousarray(a.transpose(2, 1, 0)))
    aff = RAS2LPS @ affine
    sp = np.linalg.norm(aff[:3, :3], axis=0)
    s.SetSpacing(tuple(float(x) for x in sp))
    s.SetDirection(tuple(float(x) for x in (aff[:3, :3] / sp).ravel()))
    s.SetOrigin(tuple(float(x) for x in aff[:3, 3]))
    return s


def resample(a: np.ndarray, affine: np.ndarray, out_affine: np.ndarray, out_shape, order: int, default: float,
             antialias: bool = True) -> np.ndarray:
    """(x, y, z) array a on `affine` -> (x, y, z) array on (out_affine, out_shape): linear (order 1, with Gaussian
    anti-aliasing where the output is coarser) or nearest neighbour (order 0); `default` outside a."""
    src_sp = np.linalg.norm(affine[:3, :3], axis=0)
    out_sp = np.linalg.norm(out_affine[:3, :3], axis=0)
    if order == 1:
        a = a.astype(np.float32)
        if antialias:
            sigma = np.maximum((out_sp / src_sp - 1) / 2, 0)  # in source voxels
            if sigma.max() > 0:
                a = ndimage.gaussian_filter(a, sigma)
    s = to_sitk(a, affine)
    ref = RAS2LPS @ out_affine
    f = sitk.ResampleImageFilter()
    f.SetSize(tuple(int(x) for x in out_shape))
    f.SetOutputSpacing(tuple(float(x) for x in out_sp))
    f.SetOutputDirection(tuple(float(x) for x in (ref[:3, :3] / out_sp).ravel()))
    f.SetOutputOrigin(tuple(float(x) for x in ref[:3, 3]))
    f.SetInterpolator(sitk.sitkLinear if order == 1 else sitk.sitkNearestNeighbor)
    f.SetDefaultPixelValue(float(default))
    return sitk.GetArrayFromImage(f.Execute(s)).transpose(2, 1, 0)


def target_grid(affine: np.ndarray, lo, hi) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Axis-aligned (RAS) grid at SPACING_XYZ covering voxel box [lo, hi) of the source."""
    corners = np.array([[x, y, z, 1] for x in (lo[0], hi[0] - 1) for y in (lo[1], hi[1] - 1)
                        for z in (lo[2], hi[2] - 1)]).T
    w = (affine @ corners)[:3]
    wmin, wmax = w.min(1), w.max(1)
    shape = np.maximum(np.ceil((wmax - wmin) / SPACING_XYZ).astype(int) + 1, 1)
    aff = np.eye(4)
    aff[:3, :3] = np.diag(SPACING_XYZ)
    aff[:3, 3] = wmin
    return aff, tuple(int(s) for s in shape)


# Binary morphology with the 6-neighbour cross (scipy.ndimage's default structure, outside the array = 0), written
# as array shifts: the same result as ndimage.binary_erosion / binary_dilation (iterations=k), several times faster
# on whole-body volumes (tests/test_inference.py checks the equality).

def _halves(ndim: int, axis: int):
    """The index tuples of [1:] and [:-1] along axis."""
    lo, hi = [slice(None)] * ndim, [slice(None)] * ndim
    lo[axis], hi[axis] = slice(1, None), slice(None, -1)
    return tuple(lo), tuple(hi)


def _cross(m: np.ndarray, iterations: int, erosion: bool) -> np.ndarray:
    m = np.asarray(m, bool)
    if m.flags.f_contiguous and not m.flags.c_contiguous:  # nibabel's arrays: work on the C-ordered transpose (the
        return _cross(m.T, iterations, erosion).T          # cross is symmetric), mixed orders make the shifts slow
    m = np.ascontiguousarray(m)
    for _ in range(iterations):
        out = m.copy()
        for axis in range(m.ndim):
            lo, hi = _halves(m.ndim, axis)
            if erosion:
                out[lo] &= m[hi]
                out[hi] &= m[lo]
                edge = [slice(None)] * m.ndim
                for i in (0, -1):
                    edge[axis] = i
                    out[tuple(edge)] = False
            else:
                out[lo] |= m[hi]
                out[hi] |= m[lo]
        m = out
    return m


def _label(m: np.ndarray, structure=None) -> tuple[np.ndarray, int]:
    """ndimage.label on the C-ordered view (several times faster on nibabel's Fortran-ordered arrays); the components
    are the same, only their numbering may differ."""
    if m.flags.f_contiguous and not m.flags.c_contiguous:
        lab, n = ndimage.label(m.T, structure=None if structure is None else np.transpose(structure))
        return lab.T, n
    return ndimage.label(m, structure=structure)


def erode(m: np.ndarray, iterations: int = 1) -> np.ndarray:
    """ndimage.binary_erosion(m, iterations=iterations)."""
    return _cross(m, iterations, True)


def dilate(m: np.ndarray, iterations: int = 1) -> np.ndarray:
    """ndimage.binary_dilation(m, iterations=iterations)."""
    return _cross(m, iterations, False)


def fill_holes_axial(m: np.ndarray) -> np.ndarray:
    """ndimage.binary_fill_holes on every axial slice m[:, :, k] of an (x, y, z) mask, with one 3D labelling: the
    background components (4-connected within their slice) that do not reach the slice's edge are holes."""
    st = np.zeros((3, 3, 3), bool)
    st[:, 1, 1] = st[1, :, 1] = True
    lab, n = _label(~m, structure=st)
    if not n:
        return m.copy()
    outside = np.zeros(n + 1, bool)
    for face in (lab[0], lab[-1], lab[:, 0], lab[:, -1]):
        outside[np.unique(face)] = True
    outside[0] = True  # label 0: the mask itself
    return m | ~outside[lab]


def body_mask(a: np.ndarray, modality: str) -> np.ndarray:
    """Rough body mask: threshold (CT -500 HU; MR and PET 10 % of the 99th percentile, smoothed), largest component,
    axial hole filling."""
    a = np.asarray(a, np.float32)
    if modality == "CT":
        m = a > -500.0
    else:
        s = ndimage.gaussian_filter(a, 1.5)
        m = s > 0.1 * float(np.percentile(s, 99))
        m = dilate(erode(m, 2), 2)  # opening
    lab, n = _label(m)
    if n == 0:
        return m
    m = lab == (np.argmax(np.bincount(lab.ravel(order="K"))[1:]) + 1)
    if modality != "CT":
        m = erode(dilate(np.pad(m, 4), 4), 4)[4:-4, 4:-4, 4:-4]  # closing
    return fill_holes_axial(m)


def field_of_view(a: np.ndarray) -> np.ndarray:
    """In-view mask of a sequence resampled onto the reference: its constant fill (the array minimum) connected to the
    volume border is out of view; a 2-voxel opening keeps thin real structures at that value from bridging."""
    fill = dilate(erode(a == a.min(), 2), 2)  # opening
    lab, n = _label(fill)
    if not n:
        return np.ones(a.shape, bool)
    border = np.zeros(n + 1, bool)
    for face in (lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[:, :, 0], lab[:, :, -1]):
        border[np.unique(face)] = True
    border[0] = False
    return ~border[lab]


def normalise(a: np.ndarray, modality: str, body: np.ndarray) -> tuple[np.ndarray, dict]:
    a = a.astype(np.float32)
    if modality == "CT":
        return np.clip(a / 1000.0, -1.0, 3.0), {"rule": "HU/1000 clipped [-1, 3]"}
    if modality == "PET":
        return np.log1p(np.maximum(a, 0)), {"rule": "log(1+SUV)"}
    vals = a[body] if body.any() else a.ravel()
    lo, hi = np.percentile(vals, [0.5, 99.5])
    a = np.clip(a, lo, hi)
    inside = a[body] if body.any() else a.ravel()
    mu, sd = float(inside.mean()), float(inside.std()) or 1.0
    return (a - mu) / sd, {"rule": "clip p0.5-p99.5 then z-score over body", "p0.5": float(lo), "p99.5": float(hi),
                           "mean": mu, "std": sd}


def _volume(img: nib.Nifti1Image) -> np.ndarray:
    a = np.asanyarray(img.dataobj).astype(np.float32)
    while a.ndim > 3:
        a = a[..., 0]
    return a


def load(paths, modalities, names=None, ref_view: bool = True) -> Volume:
    """Preprocess one case: `paths` NIfTI files (the first is the reference), `modalities` one of MODALITIES each.
    PET must be in SUV, CT in HU."""
    paths = [Path(p) for p in paths]
    modalities = [m.upper() for m in modalities]
    if not paths or len(paths) != len(modalities):
        raise ValueError("one modality per image, at least one image")
    if len(paths) > S_MAX:
        raise ValueError(f"at most {S_MAX} sequences")
    bad = [m for m in modalities if m not in MODALITIES]
    if bad:
        raise ValueError(f"modalities {bad}: expected {MODALITIES}")
    ref = nib.load(str(paths[0]))
    ref_aff, ref_shape = ref.affine, ref.shape[:3]
    arrays, covers = [], []
    for p in paths:
        img = nib.load(str(p))
        a = _volume(img)
        if a.shape == ref_shape and np.allclose(img.affine, ref_aff, atol=1e-3):
            arrays.append(a)
            covers.append(None)
            continue
        fill = float(a.min())  # the conversion's rule: filled with the sequence's minimum outside its own view
        arrays.append(resample(a, img.affine, ref_aff, ref_shape, 1, fill, antialias=False))
        covers.append(resample(np.ones(a.shape, np.uint8), img.affine, ref_aff, ref_shape, 0, 0) > 0)

    body_i = next((i for i, m in enumerate(modalities) if m == "CT"), 0)
    body = body_mask(arrays[body_i], "CT" if modalities[body_i] == "CT" else "MR")
    if body.any():
        ext = [np.flatnonzero(body.any(axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
        m = np.ceil(MARGIN_MM / np.linalg.norm(ref_aff[:3, :3], axis=0)).astype(int)
        lo = np.maximum(np.array([e[0] for e in ext]) - m, 0)
        hi = np.minimum(np.array([e[-1] for e in ext]) + 1 + m, ref_shape)
    else:
        lo, hi = np.zeros(3, int), np.array(ref_shape)
    out_aff, out_shape = target_grid(ref_aff, lo, hi)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    crop_aff = ref_aff.copy()
    crop_aff[:3, 3] = (ref_aff @ np.array([*lo, 1]))[:3]

    body_out = resample(body[sl].astype(np.uint8), crop_aff, out_aff, out_shape, 0, 0) > 0
    seen = (resample(field_of_view(arrays[0])[sl].astype(np.uint8), crop_aff, out_aff, out_shape, 0, 0) > 0
            if ref_view else np.ones(out_shape, bool))
    images = np.empty((len(paths),) + tuple(out_shape[::-1]), np.float32)
    in_view = np.ones(images.shape, bool)
    has_fov, norm = False, []
    for i, (a, mod) in enumerate(zip(arrays, modalities)):
        default = -1000.0 if mod == "CT" else 0.0 if mod == "PET" else float(a[sl].min())
        r = resample(a[sl], crop_aff, out_aff, out_shape, 1, default)
        view = body_out
        if i > 0:
            fov = field_of_view(a)
            if covers[i] is not None:
                fov &= covers[i]
            fov = resample(fov[sl].astype(np.uint8), crop_aff, out_aff, out_shape, 0, 0) > 0
            if int((body_out & seen & ~fov).sum()) > FOV_MISSING * max(int(body_out.sum()), 1):
                view = body_out & fov
                in_view[i] = fov.transpose(2, 1, 0)
                has_fov = True
        r, info = normalise(r, mod, view)
        norm.append(info)
        r = np.clip(np.rint(r / SLOPE), -32768, 32767) * SLOPE  # the training data's int16 storage
        images[i] = r.transpose(2, 1, 0)
    return Volume(images=images, modalities=modalities, affine=out_aff, reference=ref,
                  in_view=in_view if has_fov else None, names=list(names or [p.name for p in paths]),
                  normalisation=norm)


def crop3d(a: np.ndarray, corner, size, fill) -> np.ndarray:
    """(..., Z, Y, X) array -> (..., *size) block whose corner is at `corner`, padded with fill."""
    out = np.full(a.shape[:-len(size)] + tuple(size), fill, dtype=a.dtype)
    src, dst = [], []
    for c, n, dim in zip(corner, size, a.shape[-len(size):]):
        s0, s1 = max(c, 0), min(c + n, dim)
        if s1 <= s0:
            return out
        src.append(slice(s0, s1))
        dst.append(slice(s0 - c, s1 - c))
    out[(Ellipsis, *dst)] = a[(Ellipsis, *src)]
    return out


def image_block(volume: Volume, corner, size) -> tuple[np.ndarray, np.ndarray]:
    """(images (S_MAX, *size) float32, present (S_MAX,) float32) of a block at corner: outside the volume a
    per-modality background value; present = in the case and in view over at least half of the block; absent
    sequences are zero."""
    s = len(volume.modalities)
    images = np.zeros((S_MAX,) + tuple(size), np.float32)
    inside = np.zeros(tuple(size), bool)
    inside[tuple(slice(max(-c, 0), max(min(n - c, s), 0)) for c, n, s in zip(corner, volume.shape, size))] = True
    for i, m in enumerate(volume.modalities):
        block = crop3d(volume.images[i], corner, size, np.float32(0))
        fill = BACKGROUND.get(m, float(block[inside].min()) if inside.any() else 0.0)
        block[~inside] = fill
        images[i] = block
    present = np.zeros(S_MAX, np.float32)
    present[:s] = 1.0
    if volume.in_view is not None:
        for i in range(s):
            if crop3d(volume.in_view[i], corner, size, False).mean() < 0.5:
                present[i] = 0.0
        if not present.any():
            present[:s] = 1.0
    images[present == 0] = 0.0
    return images, present
