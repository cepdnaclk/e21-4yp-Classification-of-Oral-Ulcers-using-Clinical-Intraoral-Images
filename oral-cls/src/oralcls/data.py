"""Labels, tables and image preprocessing for the DEMO proxy task.

Plain-language summary
----------------------
* The demo dataset (Piyarathne et al. 2024) has four image categories:
  Healthy, Benign, OPMD, OCA. They are NOT our ulcer classes.
* We map them onto a two-level task with the same SHAPE as our real pipeline:
    Level 1: healthy / benign / suspicious   (suspicious = OPMD + OCA)
    Level 2: opmd / oca                      (only for suspicious cases)
  plus a flat 4-class version for comparison.
* The mapping lives only here. Member 1's manifest keeps these as NA on purpose.

Image preprocessing (the encoder interface):
  load_image (EXIF-upright RGB uint8)  ->  letterbox to size x size (pad with 0,
  never crop)  ->  scale to 0-1  ->  normalise with the model's ImageNet mean/std.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from oralseg.io import load_image
from oralseg.paths import Paths

# ---- label mapping (demo only) -------------------------------------------------
L1_CLASSES = ["healthy", "benign", "suspicious"]
L2_CLASSES = ["opmd", "oca"]
FLAT_CLASSES = ["healthy", "benign", "opmd", "oca"]

_FLAT = {"Healthy": "healthy", "Benign": "benign", "OPMD": "opmd", "OCA": "oca"}
_L1 = {"healthy": "healthy", "benign": "benign", "opmd": "suspicious", "oca": "suspicious"}


def add_demo_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add flat / l1 / l2 label columns from the manifest's source_category."""
    df = df.copy()
    df["flat"] = df["source_category"].map(_FLAT)
    assert df["flat"].notna().all(), "unexpected source_category value"
    df["l1"] = df["flat"].map(_L1)
    df["l2"] = df["flat"].where(df["l1"] == "suspicious", "NA")
    return df


# ---- tables ---------------------------------------------------------------------
def manifest_path(P: Paths) -> Path:
    return P.derived_root / "manifest" / "manifest_v0.csv"


def split_path(P: Paths) -> Path:
    # PROVISIONAL Member 2 split; replace with Member 1's official split when it exists.
    return P.derived_root / "splits" / "split_v0_demo_m2.csv"


def load_table(P: Paths) -> pd.DataFrame:
    """Included images of the manifest + demo labels + split column."""
    m = pd.read_csv(manifest_path(P), dtype=str)
    m = m[m["include"].str.lower() == "true"].copy()
    s = pd.read_csv(split_path(P), dtype=str)[["image_id", "split"]]
    m = m.drop(columns=["split"]).merge(s, on="image_id", how="inner", validate="one_to_one")
    per_patient = m.groupby("patient_id")["split"].nunique()
    assert (per_patient == 1).all(), "LEAKAGE: a patient appears in more than one split"
    return add_demo_labels(m)


# ---- preprocessing --------------------------------------------------------------
def letterbox(img: np.ndarray, size: int) -> np.ndarray:
    """Resize the longest side to `size`, pad the rest with black. Never crops."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = Image.fromarray(img).resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def to_tensor(img: np.ndarray, mean, std) -> torch.Tensor:
    """HWC uint8 -> CHW float, scaled to 0-1, then normalised."""
    x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    m = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    sd = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (x - m) / sd


class ImageDataset(torch.utils.data.Dataset):
    """Deterministic dataset for feature extraction (NO augmentation)."""

    def __init__(self, files: list[Path], size: int, mean, std):
        self.files, self.size, self.mean, self.std = files, size, mean, std

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> torch.Tensor:
        img = letterbox(load_image(self.files[i]), self.size)
        return to_tensor(img, self.mean, self.std)
