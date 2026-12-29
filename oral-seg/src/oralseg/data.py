"""Step 7: dataset, cache and transforms for segmentation — dataset-independent.

Pipeline per sample:
  cache (longest side 1024, made once from the originals by scripts/build_cache.py)
  -> [train only] flip / affine / brightness-contrast   (image AND mask together)
  -> letterbox to 512: resize longest side, pad with 0   (never stretch, never crop)
  -> image: /255 then ImageNet mean/std;  mask: binary 0/1 (lesion ids > 0 -> 1)

Rules enforced here (CLAUDE.md §4-5):
  * masks are resized with NEAREST only, padded with 0, and never get intensity transforms
  * no hue/colour shifts (colour is diagnostic); val/test get no augmentation at all
  * fixed augmentation settings, shared by every comparison experiment
"""
from __future__ import annotations

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from oralseg.enhance import METHODS

CACHE_SIZE = 1024
INPUT_SIZE = 512
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MASK_KINDS = ("lesion", "cavity")


# ---------------------------------------------------------------- cache
def cache_root(derived_root: Path, size: int = CACHE_SIZE, version: str = "v0") -> Path:
    return Path(derived_root) / f"cache_{size}_{version}"


def cache_paths(root: Path, image_id: str) -> dict[str, Path]:
    return {"image": root / "img" / f"{image_id}.jpg",
            **{k: root / k / f"{image_id}.png" for k in MASK_KINDS}}


def shrink(img: np.ndarray, masks: dict[str, np.ndarray], longest: int = CACHE_SIZE):
    """Downscale so the longest side is `longest` (never upscale).

    Image: INTER_AREA (best for shrinking). Masks: INTER_NEAREST, so label values are kept.
    """
    h, w = img.shape[:2]
    for k, m in masks.items():
        assert m.shape == (h, w), f"{k} mask {m.shape} != image {(h, w)}"
    s = min(1.0, longest / max(h, w))
    if s == 1.0:
        return img, masks
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return (cv2.resize(img, size, interpolation=cv2.INTER_AREA),
            {k: cv2.resize(m, size, interpolation=cv2.INTER_NEAREST) for k, m in masks.items()})


# ---------------------------------------------------------------- transforms
def letterbox(size: int = INPUT_SIZE) -> list:
    return [
        A.LongestMaxSize(max_size=size, interpolation=cv2.INTER_AREA, mask_interpolation=cv2.INTER_NEAREST),
        A.PadIfNeeded(min_height=size, min_width=size, position="center",
                      border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0),
    ]


def augmentations() -> list:
    """Conventional starting values, NOT tuned. Geometric ops move image and mask together;
    RandomBrightnessContrast touches the image only (albumentations never applies it to masks)."""
    return [
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1), rotate=(-15, 15),
                 interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST,
                 border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
    ]


def noise_augmentation() -> list:
    """PRE-05 only, not in the baseline. Std is a fraction of 255; conventional, not tuned."""
    return [A.GaussNoise(std_range=(0.01, 0.05), p=0.5)]


def build_transforms(train: bool, size: int = INPUT_SIZE, noise_aug: bool = False) -> A.Compose:
    # Augment at cache resolution first (sharper zooms), then letterbox.
    ops = augmentations() if train else []
    if train and noise_aug:
        ops += noise_augmentation()
    ops += letterbox(size)
    ops.append(A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0))
    return A.Compose(ops)


# ---------------------------------------------------------------- dataset
def load_split_table(manifest_csv: Path, split_csv: Path, split: str) -> pd.DataFrame:
    """Included images of one split. Asserts the split file and manifest agree."""
    man = pd.read_csv(manifest_csv, dtype={"image_id": str}, keep_default_na=False)
    spl = pd.read_csv(split_csv, dtype={"image_id": str}, keep_default_na=False)
    assert set(man.image_id) == set(spl.image_id), "manifest and split file list different images"
    df = man.drop(columns=["split"]).merge(spl[["image_id", "split"]], on="image_id")
    df = df[(df["include"].astype(str) == "True") & (df["split"] == split)]
    assert len(df), f"no included images in split {split!r}"
    return df.reset_index(drop=True)


def worker_init(worker_id: int) -> None:
    """Pass as DataLoader(worker_init_fn=worker_init) whenever num_workers > 0.

    * Each worker receives a pickled COPY of the transform with the SAME random state, so
      without reseeding all workers (and every epoch) repeat identical augmentations.
      torch.initial_seed() differs per worker and per epoch, and follows torch.manual_seed,
      so runs stay reproducible.
    * cv2.setNumThreads(0): stops OpenCV threads in every worker fighting over the CPU.
    """
    cv2.setNumThreads(0)
    info = torch.utils.data.get_worker_info()
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    if info is not None and hasattr(info.dataset, "tf"):
        info.dataset.tf.set_random_seed(seed)


class SegDataset(Dataset):
    """Returns dict(image=float32 [3,H,W], mask=float32 [C,H,W] in {0,1}, image_id=str).

    targets=("lesion",) for variant B (baseline); ("cavity","lesion") for variant C
    (two sigmoid channels, a pixel can be both).
    enhance: preprocessing from oralseg.enhance, applied to every split, at cache resolution.
    noise_aug: extra augmentation, ignored unless train=True.
    """

    def __init__(self, table: pd.DataFrame, cache: Path, train: bool,
                 targets: tuple[str, ...] = ("lesion",), size: int = INPUT_SIZE,
                 enhance: str = "none", noise_aug: bool = False):
        assert all(t in MASK_KINDS for t in targets)
        self.ids = table["image_id"].tolist()
        self.cache, self.targets = Path(cache), targets
        self.enhance = None if enhance == "none" else METHODS[enhance]
        self.tf = build_transforms(train, size, noise_aug)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict:
        iid = self.ids[i]
        p = cache_paths(self.cache, iid)
        bgr = cv2.imread(str(p["image"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(p["image"])
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # OpenCV loads BGR (CLAUDE.md §5)
        if self.enhance:
            img = self.enhance(img)
        masks = []
        for t in self.targets:
            m = cv2.imread(str(p[t]), cv2.IMREAD_UNCHANGED)
            if m is None:
                raise FileNotFoundError(p[t])
            masks.append((m > 0).astype(np.uint8))
        out = self.tf(image=img, masks=masks)
        return {
            "image": torch.from_numpy(out["image"].transpose(2, 0, 1).copy()),
            "mask": torch.from_numpy(np.stack(out["masks"]).astype(np.float32)),
            "image_id": iid,
        }
