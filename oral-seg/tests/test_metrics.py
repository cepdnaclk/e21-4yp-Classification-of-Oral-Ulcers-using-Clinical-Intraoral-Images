import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.metrics import per_image, summarise  # noqa: E402
from oralseg.model import BCEDiceLoss  # noqa: E402


def t(*masks):
    return torch.stack([torch.tensor(m, dtype=torch.float32)[None] for m in masks])


def test_per_image_dice_iou():
    ref = t([[1, 1, 0, 0]], [[0, 0, 0, 0]])
    prob = t([[0.9, 0.2, 0.8, 0.1]], [[0.1, 0.7, 0.0, 0.0]])
    a, b = per_image(prob, ref)
    assert a["has_lesion"] and math.isclose(a["dice"], 2 * 1 / (2 + 2)) and math.isclose(a["iou"], 1 / 3)
    assert not b["has_lesion"] and b["fp_any"] == 1.0 and math.isclose(b["fp_frac"], 0.25)


def test_summary_is_mean_of_images_not_pooled():
    # big lesion perfect, small lesion missed: per-image mean = 0.5; pooled would be ~0.99
    big = [[1] * 100 + [0] * 4]
    small = [[0] * 100 + [1] * 4]
    rows = per_image(t(big, [[0] * 104]), t(big, small))
    s = summarise(rows)
    assert math.isclose(s["dice"], 0.5) and math.isclose(s["missed"], 0.5)
    assert math.isnan(s["fp_any"])  # no normal images -> not reported, not 0


def test_loss_lower_for_better_prediction():
    y = t([[1, 1, 0, 0]])
    good = BCEDiceLoss()(torch.tensor([[[[5.0, 5.0, -5.0, -5.0]]]]), y)
    bad = BCEDiceLoss()(torch.tensor([[[[-5.0, -5.0, 5.0, 5.0]]]]), y)
    assert good < bad and torch.isfinite(good)


def test_loss_finite_on_all_empty_batch():
    y = t([[0, 0, 0, 0]], [[0, 0, 0, 0]])
    assert torch.isfinite(BCEDiceLoss()(torch.zeros(2, 1, 1, 4), y))
