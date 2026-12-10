"""IMPACT-Seg-Lesion: lesion detection and interactive lesion segmentation in CT, MR and PET (inference)."""
from .detection import candidates, infer, lesions
from .interactive import InteractiveSession
from .model import FusionUNet
from .preprocessing import Volume, load
from .prompts import LassoPrompt, lasso_from_masks, lasso_from_polygons
from .weights import load_network

__version__ = "0.4.0"

__all__ = ["FusionUNet", "InteractiveSession", "LassoPrompt", "Volume", "candidates", "infer", "lasso_from_masks",
           "lasso_from_polygons", "lesions", "load", "load_network"]
