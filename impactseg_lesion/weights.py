"""Loading networks: release files, KonfAI checkpoints and kept-weights files, local or on the Hugging Face Hub.

Accepted files (torch.load):
- a release file (`impactseg-lesion export`): {"format": "impactseg-lesion", "state_dict": FusionUNet state,
  "meta": {...}} ("format": "oncorep" before 0.4.0), tensors and plain values only, loaded with weights_only=True;
- a KonfAI checkpoint or kept-weights file: {"Model": {"LesionFusionNet": {"Logits.<FusionUNet key>": ...}}} (the
  kept weights hold the EMA weights under "Model");
- a bare FusionUNet state dict.
The architecture (widths, depths, prompt channels, deep-supervision heads) is read from the tensors.

A weights argument is a local path, "hf://<user>/<repo>/<file>" (downloaded with huggingface_hub, cached), or the
name of a released model (MODELS), fetched from IMPACTSEG_LESION_HF_REPO (default HF_REPO).
"""
import os
import warnings
from pathlib import Path

import torch

from .model import FusionUNet

HF_REPO = "HCedric/IMPACT-Seg-Lesion"
MODELS = {  # released name -> file in the Hugging Face repository
    "detector": "detector.pt",
    "interactive": "interactive.pt",
}
FORMAT = "impactseg-lesion"
FORMATS = (FORMAT, "oncorep")  # release files written before 0.4.0 say "oncorep"


def resolve(spec: str | os.PathLike) -> tuple[Path, bool]:
    """(local path, downloaded) for a weights argument (see the module docstring)."""
    s = str(spec)
    if s in MODELS or s.startswith("hf://"):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:  # pragma: no cover
            raise ImportError("downloading weights needs huggingface_hub: pip install 'impactseg-lesion[hub]'") from e
        if s in MODELS:
            repo, filename = os.environ.get("IMPACTSEG_LESION_HF_REPO", HF_REPO), MODELS[s]
        else:
            parts = s[len("hf://"):].split("/")
            if len(parts) < 3:
                raise ValueError(f"{s}: expected hf://<user>/<repo>/<file>")
            repo, filename = "/".join(parts[:2]), "/".join(parts[2:])
        return Path(hf_hub_download(repo_id=repo, filename=filename)), True
    p = Path(s)
    if not p.exists():
        raise FileNotFoundError(f"{p}: no such weights file (or a released name: {', '.join(MODELS)})")
    return p, False


def read(spec: str | os.PathLike):
    """The loaded file. Tensors and plain values only (weights_only=True); a local file that holds other objects (a
    full KonfAI checkpoint may) is loaded in full, with a warning: load only files you trust."""
    path, downloaded = resolve(spec)
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # pickle.UnpicklingError, or a missing class in the allow-list
        if downloaded:
            raise
        warnings.warn(f"{path}: not loadable with weights_only=True ({type(e).__name__}); loading it in full")
        return torch.load(path, map_location="cpu", weights_only=False)


def state_dict_of(obj) -> dict[str, torch.Tensor]:
    """The FusionUNet state dict inside a loaded file."""
    if isinstance(obj, dict) and obj.get("format") in FORMATS:
        return obj["state_dict"]
    if isinstance(obj, dict) and "Model" in obj:
        model = obj["Model"]
        state = model["LesionFusionNet"] if "LesionFusionNet" in model else model
        return {k[len("Logits."):]: v for k, v in state.items() if k.startswith("Logits.")}
    if isinstance(obj, dict) and "encoder.stem.0.weight" in obj:
        return obj
    raise ValueError("not a FusionUNet checkpoint (no 'format', 'Model' or encoder weights)")


def architecture(state: dict[str, torch.Tensor]) -> dict:
    """FusionUNet keyword arguments read from a state dict."""
    n_stages = 1 + max(int(k.split(".")[2]) for k in state if k.startswith("encoder.stages."))
    features = [int(state[f"encoder.stages.{i}.0.conv1.weight"].shape[0]) for i in range(n_stages)]
    blocks = [1 + max(int(k.split(".")[3]) for k in state if k.startswith(f"encoder.stages.{i}."))
              for i in range(n_stages)]
    stem = state["encoder.stem.0.weight"]
    return {
        "in_channels": int(stem.shape[1]),
        "features": features,
        "blocks": blocks,
        "dim": stem.dim() - 2,
        "prompt_channels": int(state["prompt.stem.0.weight"].shape[1]) if "prompt.stem.0.weight" in state else 0,
        "deep_supervision": len({k.split(".")[1] for k in state if k.startswith("ds_heads.")}),
    }


def load_network(spec: str | os.PathLike, device: str | torch.device = "cpu") -> FusionUNet:
    """A FusionUNet in eval mode on device, from a weights argument."""
    state = state_dict_of(read(spec))
    net = FusionUNet(**architecture(state))
    net.load_state_dict(state)
    return net.to(device).eval()


def export(src: str | os.PathLike, out: str | os.PathLike, **meta) -> dict:
    """Write a release file (state dict, architecture and meta) from any accepted file; returns its meta."""
    obj = read(src)
    state = {k: v.detach().float().clone().contiguous() if v.is_floating_point() else v.detach().clone()
             for k, v in state_dict_of(obj).items()}
    info = {"architecture": architecture(state), **meta}
    if isinstance(obj, dict):
        for key in ("epoch", "it", "ema"):
            if key in obj and key not in info and isinstance(obj[key], (int, float, str, bool)):
                info[key] = obj[key]
    torch.save({"format": FORMAT, "state_dict": state, "meta": info}, out)
    return info
