"""Loading networks: KonfAI checkpoints, kept-weights files, release files, local or on the Hugging Face Hub.

Accepted files (torch.load):
- a release file (export_weights.py): {"format": "oncorep", "state_dict": FusionUNet state, "meta": {...}};
- a KonfAI checkpoint or kept-weights file: {"Model": {"LesionFusionNet": {"Logits.<FusionUNet key>": ...}}} (the
  kept weights hold the EMA weights under "Model");
- a bare FusionUNet state dict.
The architecture (widths, depths, prompt channels, deep-supervision heads) is read from the tensors.

A weights argument is a local path or "hf://<user>/<repo>/<file>" (downloaded with huggingface_hub, cached), or the
name of a released model (MODELS), fetched from ONCOREP_HF_REPO (default HF_REPO).
"""
import os
from pathlib import Path

import torch

from .model import FusionUNet

HF_REPO = "HEMONCedric/IMPACT-OncoRep"  # where the weights will be published
MODELS = {  # released name -> file in the Hugging Face repository
    "detector": "detector_3d_fold0.pt",
    "interactive-v1": "interactive_v1_fold0.pt",
    "interactive-v2": "interactive_v2_fold0.pt",
}
FORMAT = "oncorep"


def resolve(spec: str | os.PathLike) -> Path:
    """A local path for a weights argument (see the module docstring)."""
    s = str(spec)
    if s in MODELS or s.startswith("hf://"):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:  # pragma: no cover
            raise ImportError("downloading weights needs huggingface_hub (pip install huggingface_hub)") from e
        if s in MODELS:
            repo, filename = os.environ.get("ONCOREP_HF_REPO", HF_REPO), MODELS[s]
        else:
            parts = s[len("hf://"):].split("/")
            if len(parts) < 3:
                raise ValueError(f"{s}: expected hf://<user>/<repo>/<file>")
            repo, filename = "/".join(parts[:2]), "/".join(parts[2:])
        return Path(hf_hub_download(repo_id=repo, filename=filename))
    p = Path(s)
    if not p.exists():
        raise FileNotFoundError(f"{p}: no such weights file (or a released name: {', '.join(MODELS)})")
    return p


def state_dict_of(obj) -> dict[str, torch.Tensor]:
    """The FusionUNet state dict inside a loaded file."""
    if isinstance(obj, dict) and obj.get("format") == FORMAT:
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
    obj = torch.load(resolve(spec), map_location="cpu", weights_only=False)
    state = state_dict_of(obj)
    net = FusionUNet(**architecture(state))
    net.load_state_dict(state)
    return net.to(device).eval()


def export(src: str | os.PathLike, out: str | os.PathLike, **meta) -> dict:
    """Write a release file (state dict, architecture and meta) from any accepted file; returns its meta."""
    obj = torch.load(resolve(src), map_location="cpu", weights_only=False)
    state = {k: v.detach().clone().contiguous() for k, v in state_dict_of(obj).items()}
    info = {"architecture": architecture(state), **meta}
    if isinstance(obj, dict):
        for key in ("epoch", "it", "ema"):
            if key in obj and key not in info:
                info[key] = obj[key]
    torch.save({"format": FORMAT, "state_dict": state, "meta": info}, out)
    return info
