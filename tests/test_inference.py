"""Inference tests on a synthetic case (python -m unittest discover tests)."""
import json
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from scipy import ndimage

from impactseg_lesion import cli, detection, preprocessing, prompts, weights
from impactseg_lesion.interactive import BLOCKS, InteractiveSession, gesture_block
from impactseg_lesion.model import FusionUNet
from impactseg_lesion.preprocessing import SLOPE, load
from impactseg_lesion.weights import export, load_network

TINY = {"features": [4, 8, 8, 8, 8, 8], "blocks": [1, 1, 1, 1, 1, 1]}


def tiny_net(prompt_channels=8, deep_supervision=2, seed=0) -> FusionUNet:
    torch.manual_seed(seed)
    net = FusionUNet(1, prompt_channels=prompt_channels, deep_supervision=deep_supervision, **TINY)
    with torch.no_grad():
        if net.prompt is not None:
            for g in net.prompt.gates:
                g.normal_()
    return net.eval()


def write_case(root: Path) -> tuple[Path, Path, np.ndarray]:
    """A CT (1 x 1 x 2.5 mm) with a body cylinder and a spherical lesion, and a PET on a coarser grid that misses the
    upper part of the body. Returns the paths and the lesion centre in world mm."""
    shape = (90, 80, 40)
    aff = np.diag([1.0, 1.0, 2.5, 1.0])
    aff[:3, 3] = [-45.0, -40.0, -50.0]
    i, j, k = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    ct = np.full(shape, -1000.0, np.float32)
    ct[(i - 45) ** 2 + (j - 40) ** 2 < 32 ** 2] = 40.0
    centre_vox = np.array([55, 40, 20])
    lesion = ((i - 55) ** 2 + (j - 40) ** 2 + ((k - 20) * 2.5) ** 2) < 8 ** 2
    ct[lesion] = 120.0
    ct_path = root / "ct.nii.gz"
    nib.save(nib.Nifti1Image(ct, aff), str(ct_path))
    pshape = (45, 40, 20)
    paff = np.diag([2.0, 2.0, 3.0, 1.0])
    paff[:3, 3] = [-45.0, -40.0, -50.0]
    pi, pj, pk = np.meshgrid(*[np.arange(n) for n in pshape], indexing="ij")
    pet = np.where((pi * 2 - 45) ** 2 + (pj * 2 - 40) ** 2 < 32 ** 2, 1.0, 0.0).astype(np.float32)
    pet[((pi * 2 + 1 - 100) ** 2 + (pj * 2 + 1 - 80) ** 2 + ((pk * 3 + 1 - 50) ** 2)) < 64] = 8.0
    pet[:, :, 12:] = 0.0  # out of view above (the fill connected to the border)
    pet_path = root / "pet.nii.gz"
    nib.save(nib.Nifti1Image(pet, paff), str(pet_path))
    centre_mm = (aff @ np.r_[centre_vox, 1])[:3]
    return ct_path, pet_path, centre_mm


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.ct, cls.pet, cls.centre_mm = write_case(cls.root)
        cls.volume = load([cls.ct, cls.pet], ["CT", "PET"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


class PreprocessingTests(Base):
    def test_grid_and_intensities(self):
        v = self.volume
        self.assertTrue(np.allclose(np.diag(v.affine)[:3], [1.5, 1.5, 2.0]))
        self.assertEqual(v.images.shape[0], 2)
        ct = v.images[0]
        self.assertGreaterEqual(ct.min(), -1.0 - 1e-6)
        self.assertLessEqual(ct.max(), 3.0 + 1e-6)
        self.assertTrue(np.allclose(ct / SLOPE, np.rint(ct / SLOPE), atol=1e-2))  # int16 steps of 0.001
        self.assertAlmostEqual(float(ct.max()), 0.12, places=2)  # the lesion, 120 HU

    def test_partial_field_of_view(self):
        v = self.volume
        self.assertIsNotNone(v.in_view)
        self.assertTrue(v.in_view[0].all())
        self.assertFalse(v.in_view[1].all())
        self.assertTrue(v.in_view[1].any())

    def test_coordinates(self):
        v = self.volume
        zyx = v.world_to_voxel(self.centre_mm)
        self.assertTrue(np.allclose(v.voxel_to_world(zyx), self.centre_mm))
        self.assertTrue(all(0 <= c < n for c, n in zip(zyx, v.shape)))
        back = v.to_reference(v.images[0], order=1)
        self.assertEqual(back.shape, nib.load(str(self.ct)).shape)


class MorphologyTests(unittest.TestCase):
    def test_same_as_scipy(self):
        rng = np.random.default_rng(0)
        for t in range(20):
            m = rng.random(tuple(rng.integers(1, 20, 3))) < rng.uniform(0.3, 0.9)
            if t % 2:
                m = np.asfortranarray(m)  # nibabel's layout
            for k in (1, 2, 4):
                self.assertTrue(np.array_equal(preprocessing.erode(m, k), ndimage.binary_erosion(m, iterations=k)))
                self.assertTrue(np.array_equal(preprocessing.dilate(m, k), ndimage.binary_dilation(m, iterations=k)))
            ref = m.copy()
            for z in range(m.shape[2]):
                ref[:, :, z] = ndimage.binary_fill_holes(m[:, :, z])
            self.assertTrue(np.array_equal(preprocessing.fill_holes_axial(m), ref))


class WeightsTests(Base):
    def test_konfai_checkpoint_and_release(self):
        net = tiny_net()
        ckpt = {"epoch": 3, "it": 30, "Model": {"LesionFusionNet": {f"Logits.{k}": v for k, v in
                                                                     net.state_dict().items()}}}
        path = self.root / "ckpt.pt"
        torch.save(ckpt, path)
        loaded = load_network(path)
        self.assertEqual(loaded.prompt_channels, 8)
        self.assertEqual(loaded.deep_supervision, 2)
        x = torch.randn(1, 8, 32, 64, 64)
        p = torch.tensor([[1.0, 1.0] + [0.0] * 6])
        c = torch.zeros(1, 8, 32, 64, 64)
        c[:, 2, 16, 32, 32] = 1
        with torch.no_grad():
            self.assertTrue(torch.allclose(net(x, p, c), loaded(x, p, c)))
        meta = export(path, self.root / "release.pt", name="test")
        self.assertEqual(meta["epoch"], 3)
        self.assertEqual(meta["architecture"]["features"], TINY["features"])
        again = load_network(self.root / "release.pt")
        with torch.no_grad():
            self.assertTrue(torch.allclose(net(x, p, c), again(x, p, c)))
        release = torch.load(self.root / "release.pt", weights_only=True)  # tensors and plain values only
        self.assertEqual(release["format"], "impactseg-lesion")
        torch.save({**release, "format": "oncorep"}, self.root / "release_0.3.pt")  # files released before 0.4.0
        old = load_network(self.root / "release_0.3.pt")
        with torch.no_grad():
            self.assertTrue(torch.allclose(net(x, p, c), old(x, p, c)))
        self.assertEqual(set(weights.MODELS), {"detector", "interactive"})
        self.assertEqual(weights.HF_REPO, "HCedric/IMPACT-Seg-Lesion")


class DetectionTests(Base):
    def test_infer_and_candidates(self):
        net = tiny_net(prompt_channels=0)
        heat, prob = detection.infer(self.volume, [net], "cpu", flip=True)
        self.assertEqual(heat.shape, self.volume.shape)
        self.assertEqual(prob.shape, self.volume.shape)
        self.assertTrue(((heat >= 0) & (heat <= 1)).all() and ((prob >= 0) & (prob <= 1)).all())
        for mode in detection.MODES:
            cands = detection.candidates(heat, prob, mode)
            self.assertLessEqual(len(cands), detection.MAX_CANDIDATES)
            self.assertTrue(all(a[0] >= b[0] for a, b in zip(cands, cands[1:])))
        labels, info = detection.lesions(prob, 0.5)
        self.assertEqual(labels.shape, self.volume.shape)
        self.assertEqual(len(info), int(labels.max()))
        for mode in detection.MODES:  # sharing the components gives the same candidates
            self.assertEqual(detection.candidates(heat, prob, mode, detection.components(prob)),
                             detection.candidates(heat, prob, mode))

    def test_peaks(self):
        rng = np.random.default_rng(1)
        for t in range(10):
            prob = rng.random((20, 30, 30)).astype(np.float32)
            if t % 2:
                prob = (np.round(prob * 4) / 4).astype(np.float32)  # ties
            comp, n = detection.components(prob)
            where, score = detection.peaks(prob, comp, n)
            best = ndimage.maximum(prob, comp, range(1, n + 1))
            self.assertTrue(np.array_equal(score, np.asarray(best, np.float32)))
            for i, z in enumerate(where, 1):
                self.assertEqual(comp[tuple(z)], i)
                tied = np.flatnonzero((comp == i).ravel() & (prob.ravel() == score[i - 1]))
                self.assertEqual(np.ravel_multi_index(tuple(z), comp.shape), tied[0])  # ties: the first in C order

    def test_suppress(self):
        rng = np.random.default_rng(2)
        pts = [(float(rng.random()), *map(int, rng.integers(0, [40, 60, 60]))) for _ in range(2000)]
        kept = detection.suppress(pts)
        self.assertLessEqual(len(kept), detection.MAX_CANDIDATES)
        sp = np.array(detection.SPACING_ZYX)
        xyz = np.array([k[1:] for k in kept]) * sp
        d = np.sqrt(((xyz[:, None] - xyz[None]) ** 2).sum(-1)) + np.eye(len(kept)) * 1e9
        self.assertGreaterEqual(d.min(), detection.CAND_MM)


class PromptTests(unittest.TestCase):
    def test_polygon_mask(self):
        m = prompts.polygon_mask((20, 20), [(2, 2), (2, 12), (12, 12), (12, 2)])
        self.assertTrue(m[5, 5] and m[2, 2] and m[12, 12])
        self.assertFalse(m[15, 15] or m[1, 5])
        self.assertTrue(100 <= m.sum() <= 121)

    def test_respect_lassos(self):
        shape = (20, 30, 30)
        ax = np.zeros((30, 30), bool)
        ax[5:25, 5:25] = True
        co = np.zeros((20, 30), bool)
        co[5:15, 5:25] = True
        sa = np.zeros((20, 30), bool)
        sa[5:15, 5:25] = True
        lasso = prompts.lasso_from_masks((10, 15, 15), ax, co, sa)
        out = prompts.respect_lassos(np.zeros(shape, bool), lasso)
        self.assertTrue(out[10, 15, 15])  # deep inside the axial lasso: decided, kept
        self.assertFalse(out[0, 0, 0])
        channels = prompts.prompt_channels(shape, lasso, n=6)
        self.assertEqual(channels.shape, (6,) + shape)
        self.assertEqual(channels[1, 10].min(), 1.0)
        with self.assertRaises(ValueError):
            prompts.prompt_channels(shape, scribbles=[np.array([[1, 1, 1]])], n=6)


class InteractiveTests(Base):
    def test_gesture_block(self):
        corner, size = gesture_block(np.array([10, 50, 50]), np.array([11, 51, 51]))
        self.assertEqual(size, BLOCKS[0])
        corner, size = gesture_block(np.array([0, 0, 0]), np.array([60, 100, 100]))  # + 20 mm: 80 x 128 x 128
        self.assertEqual(size, BLOCKS[1])
        self.assertTrue(all(c < 0 + 1 and c + s >= 60 for c, s in zip(corner[:1], size[:1])))
        corner, size = gesture_block(np.array([0, 0, 0]), np.array([120, 300, 300]))
        self.assertEqual(size, (160, 352, 352))  # larger than every block: multiples of 32

    def test_session(self):
        v = self.volume
        session = InteractiveSession(v, tiny_net(), "cpu")
        c = np.rint(v.world_to_voxel(self.centre_mm)).astype(int)
        session.add_click(c)
        pred = session.predict()
        self.assertEqual(pred.probability.shape, BLOCKS[0])
        self.assertEqual(session.mask.shape, v.shape)
        corner = session.corner
        session.add_click(c + [1, 2, 0], positive=False)
        session.add_scribble([c, c + [0, 3, 3]], positive=True)
        session.predict()
        self.assertEqual(session.corner, corner)  # same block, images not encoded again
        self.assertEqual(session.probability().shape, v.shape)

    def test_box_clipped(self):
        v = self.volume
        session = InteractiveSession(v, tiny_net(), "cpu")
        session.set_box((-5, -5, -5), (3, 10, 10))
        self.assertTrue(np.array_equal(session.box[0], [0, 0, 0]))
        with self.assertRaises(ValueError):
            session.set_box((-9, -9, -9), (-1, 5, 5))
        session.predict()

    def test_six_channel_network(self):
        session = InteractiveSession(self.volume, tiny_net(prompt_channels=6), "cpu")
        with self.assertRaises(ValueError):
            session.add_scribble([[5, 5, 5]])
        with self.assertRaises(ValueError):
            InteractiveSession(self.volume, tiny_net(prompt_channels=0), "cpu")

    def test_lassos_kept(self):
        v = self.volume
        c = tuple(int(x) for x in np.rint(v.world_to_voxel(self.centre_mm)))
        z, y, x = c
        sh = v.shape
        ax = np.zeros((sh[1], sh[2]), bool)
        ax[y - 5:y + 6, x - 5:x + 6] = True
        co = np.zeros((sh[0], sh[2]), bool)
        co[z - 4:z + 5, x - 5:x + 6] = True
        sa = np.zeros((sh[0], sh[1]), bool)
        sa[z - 4:z + 5, y - 5:y + 6] = True
        session = InteractiveSession(v, tiny_net(), "cpu")
        session.set_lassos(prompts.lasso_from_masks(c, ax, co, sa))
        session.predict()
        self.assertTrue(session.mask[z, y, x])  # the centre of the lassos is decided: kept
        self.assertFalse(session.mask[z, 0, 0])


class CliTests(Base):
    def test_segment_and_detect(self):
        net = tiny_net()
        w = self.root / "inter.pt"
        torch.save({"Model": {"LesionFusionNet": {f"Logits.{k}": t for k, t in net.state_dict().items()}}}, w)
        spec = {"space": "world", "clicks": [self.centre_mm.tolist()],
                "corrections": [{"click": (self.centre_mm + [3, 0, 0]).tolist(), "positive": False},
                                {"scribble": [self.centre_mm.tolist(), (self.centre_mm + [0, 4, 0]).tolist()]}]}
        pj = self.root / "prompts.json"
        pj.write_text(json.dumps(spec))
        out = self.root / "mask.nii.gz"
        cli.main(["segment", "--images", str(self.ct), str(self.pet), "--modalities", "CT", "PET", "--weights", str(w),
                  "--prompts", str(pj), "--out", str(out), "--probability", str(self.root / "prob.nii.gz"),
                  "--device", "cpu"])
        self.assertEqual(nib.load(str(out)).shape, nib.load(str(self.ct)).shape)
        d = tiny_net(prompt_channels=0)
        wd = self.root / "det.pt"
        torch.save(d.state_dict(), wd)
        cli.main(["detect", "--images", str(self.ct), "--modalities", "CT", "--weights", str(wd), "--out",
                  str(self.root / "det"), "--device", "cpu"])
        for name in ("heat.nii.gz", "probability.nii.gz", "lesions.nii.gz", "candidates.csv", "lesions.json"):
            self.assertTrue((self.root / "det" / name).exists(), name)
        # several lesions in one file: a label map
        c = self.centre_mm.tolist()
        spec = {"space": "world", "lesions": [{"clicks": [c]}, {"box": [(self.centre_mm - 6).tolist(),
                                                                         (self.centre_mm + 6).tolist()]},
                                              {"space": "grid", "scribbles": [[[10, 20, 20], [10, 25, 30]]]}]}
        pj.write_text(json.dumps(spec))
        out = self.root / "labels.nii.gz"
        cli.main(["segment", "--images", str(self.ct), "--modalities", "CT", "--weights", str(w), "--prompts", str(pj),
                  "--out", str(out), "--probability", str(self.root / "probs.nii.gz"), "--device", "cpu"])
        lab = np.asanyarray(nib.load(str(out)).dataobj)
        self.assertEqual(lab.dtype, np.uint16)
        self.assertLessEqual(int(lab.max()), 3)


if __name__ == "__main__":
    unittest.main()
