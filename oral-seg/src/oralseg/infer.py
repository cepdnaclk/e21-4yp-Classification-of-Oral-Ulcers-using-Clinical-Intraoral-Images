"""Shared inference for evaluation (Step 9) and crops (Step 10): one code path, so the
crops handed to the classifier come from exactly the predictions that were evaluated."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from oralseg.data import SegDataset, cache_root, load_split_table, worker_init
from oralseg.evaluate import content_box
from oralseg.model import build_model


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_table(derived_root: Path, split: str) -> pd.DataFrame:
    """Included images of a split + their cache size (needed to undo the letterbox)."""
    R = Path(derived_root)
    tab = load_split_table(R / "manifest" / "manifest_v0.csv", R / "splits" / "split_v0.csv", split)
    meta = pd.read_csv(cache_root(R) / "cache_meta_v0.csv", dtype={"image_id": str})
    tab = tab.merge(meta[["image_id", "cache_w", "cache_h"]], on="image_id", how="left")
    assert tab.cache_w.notna().all(), "images missing from cache; run build_cache.py"
    tab[["cache_w", "cache_h"]] = tab[["cache_w", "cache_h"]].astype(int)
    return tab


def load_run(run: Path, ckpt: str, device: torch.device):
    cfg = json.loads((Path(run) / "config.json").read_text())
    targets = tuple(cfg.get("targets", ["lesion"]))  # runs made before experiments.yaml have no recipe keys
    model = build_model(cfg["arch"], cfg["encoder"], pretrained=False, classes=len(targets))
    # Kept on the model so predict() cannot forget the preprocessing this run was trained with.
    model.recipe = {"targets": targets, "enhance": cfg.get("enhance", "none")}
    ck = torch.load(Path(run) / ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck, cfg


@torch.no_grad()
def predict(model, tab: pd.DataFrame, derived_root: Path, device: torch.device, batch: int = 8) -> dict:
    """image_id -> 512x512 letterboxed lesion probability (float16)."""
    ds = SegDataset(tab, cache_root(derived_root), train=False, enhance=model.recipe["enhance"])
    ch = model.recipe["targets"].index("lesion")
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2, worker_init_fn=worker_init)
    probs = {}
    for b in dl:
        p = torch.sigmoid(model(b["image"].to(device)).float()).cpu().numpy()[:, ch]
        for iid, pi in zip(b["image_id"], p):
            probs[iid] = pi.astype(np.float16)
    return probs


def letterbox_boxes(tab: pd.DataFrame) -> dict:
    """(cache_h, cache_w) -> content box inside the 512 letterbox."""
    return {(h, w): content_box(h, w) for h, w in set(zip(tab.cache_h, tab.cache_w))}


def training_lesion_sizes(derived_root: Path) -> tuple[pd.Series, pd.Series]:
    """(per-image total lesion %, per-lesion %) on TRAINING images, % of image area."""
    R = Path(derived_root)
    tr = load_split_table(R / "manifest" / "manifest_v0.csv", R / "splits" / "split_v0.csv", "train")
    tr = tr[["image_id", "width", "height"]]
    st = pd.read_csv(R / "masks_v0" / "mask_stats_v0.csv", dtype={"image_id": str}).merge(tr, on="image_id")
    st = st[st.lesion_px > 0]
    ins = pd.read_csv(R / "masks_v0" / "lesion_instances_v0.csv", dtype={"image_id": str}).merge(tr, on="image_id")
    return (100 * st.lesion_px / (st.width * st.height)).reset_index(drop=True), \
           (100 * ins.own_px / (ins.width * ins.height)).reset_index(drop=True)
