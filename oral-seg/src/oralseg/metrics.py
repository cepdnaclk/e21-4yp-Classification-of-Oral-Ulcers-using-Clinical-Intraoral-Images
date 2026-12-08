"""Segmentation metrics, computed PER IMAGE then averaged (CLAUDE.md §5 Reporting).

Conventions:
  * Dice/IoU only on images whose reference mask is non-empty (lesion images).
  * Images with an empty reference (normal mucosa) are scored for false positives instead:
    fp_any = predicted any lesion pixel; fp_frac = fraction of the image predicted as lesion.
  * Never pooled over all pixels (pooling lets large lesions hide failures on small ones).
"""
from __future__ import annotations

import numpy as np
import torch

THRESHOLD = 0.5  # fixed; never tuned on the test set


@torch.no_grad()
def per_image(prob: torch.Tensor, target: torch.Tensor, threshold: float = THRESHOLD) -> list[dict]:
    """prob, target: [B, 1, H, W] (prob in 0..1, target in {0,1}). One dict per image."""
    pred = prob > threshold
    ref = target > 0.5
    out = []
    for p, r in zip(pred.flatten(1), ref.flatten(1)):
        tp = (p & r).sum().item()
        np_, nr = p.sum().item(), r.sum().item()
        if nr > 0:
            out.append({"has_lesion": True, "dice": 2 * tp / (np_ + nr),
                        "iou": tp / (np_ + nr - tp), "ref_px": nr, "pred_px": np_})
        else:
            out.append({"has_lesion": False, "fp_any": float(np_ > 0),
                        "fp_frac": np_ / p.numel(), "ref_px": 0, "pred_px": np_})
    return out


def summarise(rows: list[dict]) -> dict:
    les = [r for r in rows if r["has_lesion"]]
    nor = [r for r in rows if not r["has_lesion"]]
    nan = float("nan")
    return {
        "n_lesion": len(les), "n_normal": len(nor),
        "dice": float(np.mean([r["dice"] for r in les])) if les else nan,
        "iou": float(np.mean([r["iou"] for r in les])) if les else nan,
        "missed": float(np.mean([r["pred_px"] == 0 for r in les])) if les else nan,
        "fp_any": float(np.mean([r["fp_any"] for r in nor])) if nor else nan,
        "fp_frac": float(np.mean([r["fp_frac"] for r in nor])) if nor else nan,
    }
