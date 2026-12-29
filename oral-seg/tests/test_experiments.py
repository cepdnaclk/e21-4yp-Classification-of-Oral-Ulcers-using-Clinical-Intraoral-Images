import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import segmentation_models_pytorch as smp
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from compare_runs import MUST_MATCH, compare  # noqa: E402
from oralseg.data import build_transforms  # noqa: E402
from oralseg.enhance import METHODS  # noqa: E402
from oralseg.experiments import EXPERIMENTS_CONFIG, load_experiments  # noqa: E402
from oralseg.model import BCEDiceLoss, build_model  # noqa: E402


def test_every_experiment_is_valid():
    exps = load_experiments()
    assert exps["SEG-01"]["change"] == {} and exps["SEG-05"]["blocked"]
    for e in exps.values():
        r = e["recipe"]
        assert r["enhance"] == "none" or r["enhance"] in METHODS
        assert "lesion" in r["targets"]


def test_two_changes_are_refused(tmp_path):
    cfg = yaml.safe_load(EXPERIMENTS_CONFIG.read_text())
    cfg["experiments"]["SEG-02"]["change"]["enhance"] = "clahe"
    f = tmp_path / "e.yaml"
    f.write_text(yaml.safe_dump(cfg))
    with pytest.raises(AssertionError, match="SEG-02: must change exactly 1"):
        load_experiments(f)


@pytest.mark.parametrize("classes", [1, 2])
def test_small_unet_shape_and_size(classes):
    m = build_model("small_unet", "none", classes=classes).eval()
    assert m(torch.zeros(1, 3, 64, 96)).shape == (1, classes, 64, 96)
    assert sum(p.numel() for p in m.parameters()) < 3e6


def test_loss_unchanged_for_baseline_and_per_channel_for_two():
    torch.manual_seed(0)
    x, y = torch.randn(3, 1, 16, 16), (torch.rand(3, 1, 16, 16) > 0.7).float()
    old = torch.nn.BCEWithLogitsLoss()(x, y) + smp.losses.DiceLoss(mode="binary", from_logits=True)(x, y)
    assert torch.isclose(BCEDiceLoss()(x, y), old)
    # big cavity perfect, small lesion missed: the lesion error must count for half of Dice
    y2 = torch.zeros(1, 2, 32, 32)
    y2[:, 0] = 1
    y2[:, 1, :2, :2] = 1
    pred = torch.where(y2 > 0, 20.0, -20.0)
    pred[:, 1] = -20
    assert BCEDiceLoss(bce_weight=0)(pred, y2) > 0.45


def test_noise_only_in_training_and_never_on_masks():
    img, mask = np.full((64, 64, 3), 128, np.uint8), np.ones((64, 64), np.uint8)
    names = lambda t: [type(o).__name__ for o in t.transforms]  # noqa: E731
    assert "GaussNoise" in names(build_transforms(True, noise_aug=True))
    assert "GaussNoise" not in names(build_transforms(True)) + names(build_transforms(False, noise_aug=True))
    assert set(np.unique(build_transforms(True, noise_aug=True)(image=img, masks=[mask])["masks"][0])) <= {0, 1}


def runs(gain=0.1, **override):
    cfgs, scores = [], []
    rng = np.random.default_rng(0)
    base = rng.uniform(0.4, 0.8, 40)
    for exp in ("SEG-01", "SEG-02"):
        for seed in (1, 2, 3):
            cfgs.append({**{k: 0 for k in MUST_MATCH}, "exp": exp, "seed": seed, "n_params": 1e6})
            dice = base + 0.01 * seed + (gain if exp == "SEG-02" else 0)
            scores.append(pd.DataFrame({"image_id": [f"{i:08x}" for i in range(41)], "patient_id": [f"P{i // 2}" for i in range(41)],
                                        "has_lesion": [True] * 40 + [False], "dice": [*dice, np.nan], "fp_any": [np.nan] * 40 + [1]}))
    cfgs[-1].update(override)
    return cfgs, scores


def test_compare_finds_a_known_difference():
    t = compare(*runs()).set_index("exp")
    assert abs(t.loc["SEG-02", "diff_vs_base"] - 0.1) < 1e-9 and t.loc["SEG-02", "diff_lo"] > 0
    assert t.loc["SEG-01", "diff_vs_base"] == 0 and t.loc["SEG-01", "seeds"] == 3
    assert abs(t.loc["SEG-01", "dice_sd_seeds"] - 0.01) < 1e-9


@pytest.mark.parametrize("override,msg", [({"lr": 1}, "differ in lr"), ({"split_sha256": "x"}, "split_sha256"),
                                          ({"seed": 2}, "more than one run"), ({"seed": 9}, "different seeds")])
def test_compare_refuses_unfair_runs(override, msg):
    with pytest.raises(AssertionError, match=msg):
        compare(*runs(**override))
