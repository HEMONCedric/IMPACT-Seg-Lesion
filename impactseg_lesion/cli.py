"""Command line: impactseg-lesion detect | segment | export.

    impactseg-lesion detect  --images ct.nii.gz pet.nii.gz --modalities CT PET --weights detector --out out_dir [--flip]
    impactseg-lesion segment --images t1c.nii.gz flair.nii.gz --modalities MR MR --weights interactive \
                    --prompts prompts.json --out mask.nii.gz [--probability prob.nii.gz]
    impactseg-lesion export  <KonfAI checkpoint or kept weights> <release.pt> [--name interactive --note ...]

The first image is the reference: outputs are written on its grid. Images must be co-registered (same patient
position); CT in HU, PET in SUV. --weights: a local file, hf://<user>/<repo>/<file>, or a released name
(impactseg_lesion.weights.MODELS). Prompt files: see prompts_from_json.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import detection, prompts
from .interactive import InteractiveSession
from .preprocessing import SPACING_ZYX, Volume, load
from .weights import MODELS, export, load_network


def _device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _log(msg: str) -> None:
    print(f"[impactseg-lesion] {msg}", file=sys.stderr, flush=True)


def to_grid(volume: Volume, points, space: str) -> np.ndarray:
    """(..., 3) points in `space` -> continuous (z, y, x) of the network grid. space: "world" (RAS mm), "voxel"
    (i, j, k indices of the reference image) or "grid" (z, y, x of the network grid)."""
    p = np.asarray(points, float)
    if space == "grid":
        return p
    if space == "voxel":
        p = volume.reference_voxel_to_world(p)
    elif space != "world":
        raise ValueError(f"space {space!r}: world, voxel or grid")
    return volume.world_to_voxel(p)


def prompts_from_json(volume: Volume, spec: dict, space: str = "world") -> tuple[dict, list[dict]]:
    """(initial prompts, corrections) on the network grid from one lesion's prompts:
    {
      "space": "world" | "voxel" | "grid",        # default: the file's, else world (RAS mm)
      "lassos": {"point": p, "axial": [p, ...], "coronal": [p, ...], "sagittal": [p, ...]},   # closed polygons
      "clicks": [p, ...], "negative_clicks": [p, ...],
      "box": [p0, p1],                            # opposite corners; same z for a 2D box on one slice
      "scribbles": [[p, ...], ...], "negative_scribbles": [[p, ...], ...],                    # polylines
      "corrections": [{"click": p, "positive": false}, {"scribble": [p, ...], "positive": true}, ...]
    }
    Every key is optional, but the initial prompts must hold at least one gesture. A prediction follows the initial
    prompts, then each correction. A file with several lesions: {"space": ..., "lesions": [<one lesion>, ...]}."""
    space = spec.get("space", space)
    g = lambda pts: to_grid(volume, pts, space)  # noqa: E731
    initial = {}
    if "lassos" in spec:
        las = spec["lassos"]
        initial["lassos"] = prompts.lasso_from_polygons(
            volume.shape, g(las["point"]), {name: g(las[name]) for name in prompts.PLANES if name in las})
    initial["clicks"] = [g(p) for p in spec.get("clicks", [])]
    initial["negative_clicks"] = [g(p) for p in spec.get("negative_clicks", [])]
    if "box" in spec:
        a, b = g(spec["box"][0]), g(spec["box"][1])
        initial["box"] = (np.rint(np.minimum(a, b)).astype(int), np.rint(np.maximum(a, b)).astype(int) + 1)
    initial["scribbles"] = [g(s) for s in spec.get("scribbles", [])]
    initial["negative_scribbles"] = [g(s) for s in spec.get("negative_scribbles", [])]
    corrections = []
    for c in spec.get("corrections", []):
        if "click" in c:
            corrections.append({"click": g(c["click"]), "positive": bool(c.get("positive", True))})
        elif "scribble" in c:
            corrections.append({"scribble": g(c["scribble"]), "positive": bool(c.get("positive", True))})
        else:
            raise ValueError(f"correction {c}: needs 'click' or 'scribble'")
    return initial, corrections


def apply_initial(session: InteractiveSession, initial: dict) -> None:
    if "lassos" in initial:
        session.set_lassos(initial["lassos"])
    for p in initial.get("clicks", []):
        session.add_click(p, True)
    for p in initial.get("negative_clicks", []):
        session.add_click(p, False)
    if "box" in initial:
        session.set_box(*initial["box"])
    for s in initial.get("scribbles", []):
        session.add_scribble(s, True)
    for s in initial.get("negative_scribbles", []):
        session.add_scribble(s, False)


def cmd_detect(a) -> None:
    device = _device(a.device)
    t0 = time.time()
    volume = load(a.images, a.modalities)
    _log(f"preprocessed {volume.shape} (z, y, x) in {time.time() - t0:.1f} s")
    nets = [load_network(w, device) for w in a.weights]
    heat, prob = detection.infer(volume, nets, device, flip=a.flip, batch=a.batch)
    _log(f"inference done in {time.time() - t0:.1f} s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    volume.save(heat, out / "heat.nii.gz")
    volume.save(prob, out / "probability.nii.gz")
    comp = detection.components(prob, a.threshold)
    labels, info = detection.lesions(prob, a.threshold, comp)
    volume.save(labels, out / "lesions.nii.gz", order=0, dtype=labels.dtype)
    inv_ref = np.linalg.inv(volume.reference.affine)
    rows = []
    shared = comp if a.threshold == detection.SEG_THRESHOLD else None
    for rank, (score, z, y, x) in enumerate(detection.candidates(heat, prob, a.mode, shared), 1):
        w = volume.voxel_to_world([z, y, x])
        ijk = (inv_ref @ np.r_[w, 1.0])[:3]
        rows.append({"rank": rank, "score": round(score, 4), "x_mm": round(float(w[0]), 2),
                     "y_mm": round(float(w[1]), 2), "z_mm": round(float(w[2]), 2),
                     "i": round(float(ijk[0]), 1), "j": round(float(ijk[1]), 1), "k": round(float(ijk[2]), 1),
                     "heat": round(float(heat[z, y, x]), 4), "probability": round(float(prob[z, y, x]), 4)})
    with open(out / "candidates.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["rank", "score"])
        writer.writeheader()
        writer.writerows(rows)
    for d in info:
        d["peak_mm"] = [round(float(v), 2) for v in volume.voxel_to_world(d.pop("peak_zyx"))]
    (out / "lesions.json").write_text(json.dumps({"threshold": a.threshold, "lesions": info}, indent=1))
    _log(f"{len(rows)} candidates ({a.mode}), {len(info)} segmented lesions -> {out}")


def segment_lesion(session: InteractiveSession, initial: dict, corrections: list[dict], name: str) -> None:
    """The initial prediction, then one after each correction (the session starts empty)."""
    session.reset()
    apply_initial(session, initial)
    session.predict()
    ml = float(np.prod(SPACING_ZYX)) / 1000.0
    _log(f"{name}: initial prediction {session.mask.sum() * ml:.2f} mL, block {session.size} at {session.corner}")
    for i, c in enumerate(corrections, 1):
        if "click" in c:
            session.add_click(c["click"], c["positive"])
        else:
            session.add_scribble(c["scribble"], c["positive"])
        session.predict()
        _log(f"{name}: correction {i}, {session.mask.sum() * ml:.2f} mL")


def cmd_segment(a) -> None:
    device = _device(a.device)
    t0 = time.time()
    volume = load(a.images, a.modalities)
    _log(f"preprocessed {volume.shape} (z, y, x) in {time.time() - t0:.1f} s")
    net = load_network(a.weights, device)
    session = InteractiveSession(volume, net, device, respect_lassos=not a.no_respect_lassos)
    spec = json.loads(Path(a.prompts).read_text())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lesions = spec.get("lesions")
    if lesions is None:  # one lesion: a binary mask
        segment_lesion(session, *prompts_from_json(volume, spec), "lesion")
        volume.save(session.mask.astype(np.uint8), out, order=0, dtype=np.uint8)
        if a.probability:
            volume.save(session.probability(), a.probability)
    else:  # several: a label map, lesion k from 1 in the file's order; a voxel two masks claim goes to the more
        # probable lesion
        if not lesions or len(lesions) > np.iinfo(np.uint16).max:
            raise ValueError("lesions: a non-empty list (at most 65535)")
        labels = np.zeros(volume.shape, np.uint16)
        claim = np.zeros(volume.shape, np.float32)  # probability of the lesion holding each voxel
        best = np.zeros(volume.shape, np.float32) if a.probability else None
        for k, item in enumerate(lesions, 1):
            segment_lesion(session, *prompts_from_json(volume, item, spec.get("space", "world")), f"lesion {k}")
            prob = session.probability()
            take = session.mask & (prob > claim)
            labels[take], claim[take] = k, prob[take]
            if best is not None:
                np.maximum(best, prob, out=best)
        volume.save(labels, out, order=0, dtype=np.uint16)
        if best is not None:
            volume.save(best, a.probability)
    _log(f"mask -> {out} ({time.time() - t0:.1f} s)")


def cmd_export(a) -> None:
    meta = {"name": a.name} if a.name else {}
    if a.note:
        meta["note"] = a.note
    info = export(a.src, a.out, **meta)
    _log(f"{a.out}: {json.dumps(info)}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="impactseg-lesion", description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(q):
        q.add_argument("--images", nargs="+", required=True, help="NIfTI images, the reference first")
        q.add_argument("--modalities", nargs="+", required=True, help="CT, MR or PET, one per image")
        q.add_argument("--device", default=None, help="cuda, cuda:1, cpu (default: cuda when available)")

    d = sub.add_parser("detect", help="whole-volume lesion detection and segmentation")
    common(d)
    d.add_argument("--weights", nargs="+", default=["detector"],
                   help=f"one or more weights (averaged); default the released detector ({', '.join(MODELS)})")
    d.add_argument("--out", required=True, help="output directory")
    d.add_argument("--mode", default="union", choices=detection.MODES, help="candidate source (default union)")
    d.add_argument("--threshold", type=float, default=0.5, help="lesion probability for lesions.nii.gz")
    d.add_argument("--flip", action="store_true", help="add the left-right mirrored pass")
    d.add_argument("--batch", type=int, default=2, help="blocks per forward pass")
    d.set_defaults(func=cmd_detect)

    s = sub.add_parser("segment", help="interactive segmentation of lesions from a prompt file")
    common(s)
    s.add_argument("--weights", default="interactive", help="interactive weights (default: the released one)")
    s.add_argument("--prompts", required=True, help="prompt file (JSON, see prompts_from_json)")
    s.add_argument("--out", required=True, help="mask NIfTI (a label map for a file with several lesions)")
    s.add_argument("--probability", default=None, help="also write the lesion probability (NIfTI)")
    s.add_argument("--no-respect-lassos", action="store_true", help="do not enforce the lassos' decided pixels")
    s.set_defaults(func=cmd_segment)

    e = sub.add_parser("export", help="write a release weights file from a KonfAI checkpoint")
    e.add_argument("src")
    e.add_argument("out")
    e.add_argument("--name", default=None)
    e.add_argument("--note", default=None)
    e.set_defaults(func=cmd_export)

    a = p.parse_args(argv)
    if hasattr(a, "modalities") and len(a.modalities) != len(a.images):
        p.error("one --modalities entry per image")
    a.func(a)


if __name__ == "__main__":
    main()
