"""Models and losses for lesion segmentation."""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


def build_model(arch: str = "unet", encoder: str = "resnet34", pretrained: bool = True,
                classes: int = 1) -> nn.Module:
    """Outputs LOGITS [B, classes, H, W]; apply sigmoid for probabilities (not softmax:
    with 2 channels for variant C a pixel can be both cavity and lesion)."""
    cls = {"unet": smp.Unet, "deeplabv3plus": smp.DeepLabV3Plus, "deeplabv3": smp.DeepLabV3}[arch]
    return cls(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
               in_channels=3, classes=classes)


class BCEDiceLoss(nn.Module):
    """BCE (per-pixel) + soft Dice (shape overlap), equal weights.

    Soft Dice is computed over the whole batch, not per image: per-image Dice is undefined
    for normal images with empty masks, which are deliberately in the training set.
    """

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
        self.wb, self.wd = bce_weight, dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.wb * self.bce(logits, target) + self.wd * self.dice(logits, target)
