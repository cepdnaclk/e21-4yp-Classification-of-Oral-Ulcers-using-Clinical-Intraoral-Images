"""Step 7 tests on synthetic images (no patient data needed)."""
import sys
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.data import (IMAGENET_MEAN, IMAGENET_STD, SegDataset, build_transforms,  # noqa: E402
                          cache_paths, shrink)


def square_pair(h=600, w=800):
    """Image whose RED channel is exactly the mask (an off-centre rectangle)."""
    m = np.zeros((h, w), np.uint8)
    m[100:250, 450:700] = 1
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = m * 255
    return img, m


def test_letterbox_shape_padding_and_aspect():
    img, m = square_pair(600, 800)  # 4:3 landscape -> 512 x 384 content, 64 px pad top/bottom
    out = build_transforms(train=False)(image=img, masks=[m])
    x, y = out["image"], out["masks"][0]
    assert x.shape == (512, 512, 3) and y.shape == (512, 512)
    assert y[:64].sum() == 0 and y[-64:].sum() == 0          # padding is background
    pad_val = (0 - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    assert np.allclose(x[0, 0], pad_val, atol=1e-4)          # padded pixels = normalised black
    rows, cols = np.nonzero(y)
    assert abs((np.ptp(cols) + 1) / (np.ptp(rows) + 1) - 250 / 150) < 0.05  # shape not stretched


@pytest.mark.parametrize("train", [False, True])
def test_mask_stays_binary(train):
    img, m = square_pair()
    tf = build_transforms(train=train)
    for _ in range(30):
        y = tf(image=img, masks=[m])["masks"][0]
        assert set(np.unique(y)) <= {0, 1}


def test_train_augmentation_keeps_mask_aligned_with_image():
    img, m = square_pair()
    tf = build_transforms(train=True)
    red_black = (0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    for _ in range(40):
        out = tf(image=img, masks=[m])
        red, y = out["image"][..., 0], out["masks"][0].astype(bool)
        if y.sum() < 50:
            continue
        # inside the mask the red channel is bright; outside it is black
        assert np.mean(red[y] > red_black + 1.0) > 0.95
        assert np.mean(red[~y] > red_black + 1.0) < 0.01


def test_eval_transform_is_deterministic():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    m = (rng.random((300, 400)) > 0.5).astype(np.uint8)
    tf = build_transforms(train=False)
    a, b = tf(image=img, masks=[m]), tf(image=img, masks=[m])
    assert np.array_equal(a["image"], b["image"]) and np.array_equal(a["masks"][0], b["masks"][0])


def test_no_colour_shifts_in_pipeline():
    names = {type(t).__name__ for t in build_transforms(train=True).transforms}
    banned = {"HueSaturationValue", "ColorJitter", "RGBShift", "ChannelShuffle", "ToGray",
              "CLAHE", "Equalize", "RandomGamma", "VerticalFlip"}
    assert not names & banned


def test_shrink_never_upscales_and_keeps_labels():
    img = np.zeros((2000, 3000, 3), np.uint8)
    mk = np.zeros((2000, 3000), np.uint8)
    mk[500:900, 1000:1600] = 2
    mk[1200:1300, 200:300] = 1
    small, sm = shrink(img, {"lesion": mk}, 1024)
    assert small.shape[:2] == (683, 1024) and sm["lesion"].shape == (683, 1024)
    assert set(np.unique(sm["lesion"])) == {0, 1, 2}         # nearest: no blended values
    tiny, tm = shrink(img[:500, :600], {"lesion": mk[:500, :600]}, 1024)
    assert tiny.shape[:2] == (500, 600)


def test_dataset_reads_cache_and_binarises(tmp_path):
    def write(iid, lesion_id):
        p = cache_paths(tmp_path, iid)
        for q in p.values():
            q.parent.mkdir(parents=True, exist_ok=True)
        img = np.zeros((768, 1024, 3), np.uint8)
        img[..., 2] = 200  # blue in RGB -> stored BGR by cv2
        cv2.imwrite(str(p["image"]), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        les = np.zeros((768, 1024), np.uint8)
        les[300:400, 300:400] = lesion_id
        cv2.imwrite(str(p["lesion"]), les)
        cv2.imwrite(str(p["cavity"]), np.ones((768, 1024), np.uint8))

    write("L-1-1", 3)   # lesion instance id 3 -> must become 1
    write("H-2-1", 0)   # healthy -> empty mask
    tab = pd.DataFrame({"image_id": ["L-1-1", "H-2-1"]})
    ds = SegDataset(tab, tmp_path, train=False)
    a, b = ds[0], ds[1]
    assert a["image"].shape == (3, 512, 512) and a["mask"].shape == (1, 512, 512)
    assert set(a["mask"].unique().tolist()) == {0.0, 1.0} and b["mask"].sum() == 0
    # RGB order kept: blue channel bright, red channel dark in the content area
    assert a["image"][2, 256, 256] > 1.0 and a["image"][0, 256, 256] < -1.0
    two = SegDataset(tab, tmp_path, train=False, targets=("cavity", "lesion"))[0]
    assert two["mask"].shape == (2, 512, 512)


def _write_one(root, iid="L-1-1"):
    p = cache_paths(root, iid)
    for q in p.values():
        q.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    cv2.imwrite(str(p["image"]), rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))
    les = np.zeros((300, 400), np.uint8)
    les[50:150, 200:350] = 1
    cv2.imwrite(str(p["lesion"]), les)
    cv2.imwrite(str(p["cavity"]), les)


def test_workers_get_different_augmentations(tmp_path):
    """Regression: without worker_init every worker repeats the same 'random' augmentation."""
    import torch
    from torch.utils.data import DataLoader
    from oralseg.data import worker_init

    _write_one(tmp_path)
    ds = SegDataset(pd.DataFrame({"image_id": ["L-1-1"] * 8}), tmp_path, train=True)
    torch.manual_seed(0)
    dl = DataLoader(ds, batch_size=1, num_workers=2, worker_init_fn=worker_init)
    masks = [b["mask"][0, 0] for b in dl]
    # worker 0 serves items 0,2,4..; worker 1 serves 1,3,5..: same position must differ
    differ = sum(not torch.equal(masks[i], masks[i + 1]) for i in range(0, 8, 2))
    assert differ >= 3
