"""The three ImageNet-pretrained encoders we compare (all via timm).

`num_classes=0` removes the final classification layer, so the model outputs the
pooled feature vector (the "encoder output" in our interface):
  resnet50        -> 2048 numbers   (baseline)
  efficientnet_b0 -> 1280 numbers   (lightweight)
  convnext_tiny   ->  768 numbers   (modern CNN)
All three use ImageNet-1k weights, so the comparison is fair.
"""
from __future__ import annotations

import timm
import torch

ENCODERS = {
    "resnet50": "resnet50.tv2_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "convnext_tiny": "convnext_tiny.fb_in1k",
}


def build_encoder(key: str) -> tuple[torch.nn.Module, dict]:
    name = ENCODERS[key]
    model = timm.create_model(name, pretrained=True, num_classes=0).eval()
    cfg = model.pretrained_cfg
    info = {
        "key": key,
        "timm_name": name,
        "mean": list(cfg.get("mean", (0.485, 0.456, 0.406))),
        "std": list(cfg.get("std", (0.229, 0.224, 0.225))),
        "feature_dim": int(model.num_features),
        "timm_version": timm.__version__,
        "torch_version": torch.__version__,
    }
    return model, info


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
