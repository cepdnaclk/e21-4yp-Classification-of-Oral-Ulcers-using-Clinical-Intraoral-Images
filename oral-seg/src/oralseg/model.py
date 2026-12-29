"""Models and losses for lesion segmentation."""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class SmallUNet(nn.Module):
    """Classical U-Net with fewer channels, no pretraining (SEG-04a). ~2 M parameters."""

    def __init__(self, classes: int = 1, widths: tuple[int, ...] = (16, 32, 64, 128, 256)):
        super().__init__()

        def block(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.down = nn.ModuleList(block(i, o) for i, o in zip((3, *widths[:-1]), widths))
        self.pool = nn.MaxPool2d(2)
        rev = widths[::-1]
        self.upconv = nn.ModuleList(nn.ConvTranspose2d(i, o, 2, stride=2) for i, o in zip(rev[:-1], rev[1:]))
        self.up = nn.ModuleList(block(2 * o, o) for o in rev[1:])
        self.head = nn.Conv2d(widths[0], classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else self.pool(x))
            skips.append(x)
        skips.pop()
        for uc, u in zip(self.upconv, self.up):
            x = u(torch.cat([uc(x), skips.pop()], dim=1))
        return self.head(x)


def build_model(arch: str = "unet", encoder: str = "resnet34", pretrained: bool = True,
                classes: int = 1) -> nn.Module:
    """Outputs LOGITS [B, classes, H, W]; apply sigmoid for probabilities (not softmax:
    with 2 channels for variant C a pixel can be both cavity and lesion)."""
    if arch == "small_unet":
        return SmallUNet(classes)
    cls = {"unet": smp.Unet, "deeplabv3plus": smp.DeepLabV3Plus, "deeplabv3": smp.DeepLabV3}[arch]
    return cls(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
               in_channels=3, classes=classes)


class BCEDiceLoss(nn.Module):
    """BCE (per-pixel) + soft Dice (shape overlap), equal weights.

    Soft Dice is computed over the whole batch, not per image: per-image Dice is undefined
    for normal images with empty masks, which are deliberately in the training set.
    With 2 channels (variant C) Dice is computed per channel, then averaged; otherwise the
    large cavity would hide errors on small lesions. For 1 channel this equals binary Dice.
    """

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = smp.losses.DiceLoss(mode="multilabel", from_logits=True)
        self.wb, self.wd = bce_weight, dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.wb * self.bce(logits, target) + self.wd * self.dice(logits, target)
