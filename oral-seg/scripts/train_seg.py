"""Step 8: train lesion segmentation (baseline SEG-01: U-Net + ImageNet ResNet34).

Reads:  manifest_v0.csv, splits/split_v0.csv, cache_1024_v0/ (build_cache.py)
Writes: <derived_root>/runs/<run_id>/config.json  everything needed to trace/reproduce the run
                                    log.csv      one row per epoch
                                    best.pt      weights with best validation Dice
                                    last.pt      weights + optimiser state (for --resume)
Uses ONLY train (learning) and val (model selection). The test split is never loaded here.

Stages (CLAUDE.md §6 step 8):
  overfit check: .venv/bin/python scripts/train_seg.py --overfit 8 --epochs 150
  speed test:    .venv/bin/python scripts/train_seg.py --time-batches 30
  full run:      .venv/bin/python scripts/train_seg.py --exp SEG-01 --seed 1   (ids: configs/experiments.yaml)
  resume:        .venv/bin/python scripts/train_seg.py --resume <run_dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oralseg.experiments import load_experiments  # noqa: E402
from oralseg.manifest import is_normal  # noqa: E402
from oralseg.data import SegDataset, cache_root, load_split_table, worker_init  # noqa: E402
from oralseg.metrics import per_image, summarise  # noqa: E402
from oralseg.model import BCEDiceLoss, build_model  # noqa: E402
from oralseg.paths import load_paths  # noqa: E402


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="SEG-01", help="id from configs/experiments.yaml, or a free name for a test run")
    ap.add_argument("--arch", default=None, help="only with a free --exp name; planned experiments fix it")
    ap.add_argument("--encoder", default=None, help="as --arch")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--lr-patience", type=int, default=5,
                    help="halve lr after this many epochs without val Dice gain (ReduceLROnPlateau)")
    ap.add_argument("--lr-factor", type=float, default=0.5)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", choices=["auto", "on", "off"], default="auto",
                    help="mixed precision. auto = ON for CUDA (project default, CLAUDE.md §8), "
                         "OFF for MPS/CPU (demo Mac only: AMP measured 2.4x slower on M1)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--overfit", type=int, default=0, help="train AND evaluate on the first N train images, no aug")
    ap.add_argument("--time-batches", type=int, default=0, help="speed test: time N training batches, then exit")
    ap.add_argument("--resume", type=Path, default=None, help="run dir to continue from its last.pt")
    return ap.parse_args()


RECIPE_KEYS = ("arch", "encoder", "targets", "enhance", "noise_aug")


def apply_recipe(a: argparse.Namespace) -> None:
    exps = load_experiments()
    if a.exp in exps:
        if a.arch or a.encoder:
            sys.exit(f"{a.exp} is defined in configs/experiments.yaml; do not pass --arch/--encoder.")
        if exps[a.exp]["blocked"]:
            sys.exit(f"{a.exp} cannot run yet: {exps[a.exp]['blocked']}")
        recipe = exps[a.exp]["recipe"]
    else:
        recipe = dict(exps["SEG-01"]["recipe"])
        recipe.update({k: v for k, v in (("arch", a.arch), ("encoder", a.encoder)) if v})
    for k in RECIPE_KEYS:
        setattr(a, k, recipe[k])


def check_cavity(cache: Path, tables: list[pd.DataFrame]) -> None:
    """Variant C: an unannotated cavity is an all-zero mask, which would teach 'no mouth here'."""
    meta = pd.read_csv(cache / "cache_meta_v0.csv", dtype={"image_id": str}).set_index("image_id")
    ids = pd.concat(tables)["image_id"]
    n = int((meta["cavity_px_full"].reindex(ids).fillna(0) == 0).sum())
    if n:
        sys.exit(f"{n} of {len(ids)} train/val images have no cavity annotation; this experiment needs them all.")


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def git_state() -> str:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "."], cwd=ROOT, text=True).strip()
        return rev + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def loader(ds, batch: int, shuffle: bool, workers: int, seed: int) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, generator=g,
                      worker_init_fn=worker_init if workers else None,
                      persistent_workers=workers > 0,
                      # BatchNorm in DeepLab crashes on a training batch of ONE image, so skip only that case.
                      drop_last=shuffle and len(ds) % batch == 1 and len(ds) > batch)


@torch.no_grad()
def evaluate(model, dl, device, loss_fn, amp: bool, ch: int = 0) -> dict:
    """ch = lesion channel. Metrics are always on the lesion only, also for variant C."""
    model.eval()
    rows, losses = [], []
    for b in dl:
        x, y = b["image"].to(device), b["mask"].to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        losses.append(loss_fn(logits.float(), y).item() * len(x))
        rows += per_image(torch.sigmoid(logits.float()[:, ch:ch + 1]).cpu(), y[:, ch:ch + 1].cpu())
    s = summarise(rows)
    s["loss"] = sum(losses) / len(rows)
    return s


def main() -> None:
    a = parse()
    P = load_paths()
    device = pick_device(a.device)
    man_csv = P.derived_root / "manifest" / "manifest_v0.csv"
    split_csv = P.derived_root / "splits" / "split_v0.csv"
    cache = cache_root(P.derived_root)

    resume = None
    if a.resume:
        resume = torch.load(a.resume / "last.pt", map_location="cpu", weights_only=False)
        saved = resume["config"]
        for k in RECIPE_KEYS:  # runs made before experiments.yaml have only arch and encoder
            setattr(a, k, saved.get(k, {"targets": ["lesion"], "enhance": "none", "noise_aug": False}.get(k)))
        for k in ("exp", "seed", "epochs", "patience", "batch", "lr", "wd", "amp", "overfit",
                  "lr_patience", "lr_factor", "min_lr"):
            setattr(a, k, saved[k])
    else:
        apply_recipe(a)
    if not isinstance(a.amp, bool):  # resumed runs already store the resolved bool
        a.amp = {"on": True, "off": False}.get(a.amp, device.type == "cuda")
    seed_all(a.seed)

    tr_tab = load_split_table(man_csv, split_csv, "train")
    va_tab = load_split_table(man_csv, split_csv, "val")
    if "cavity" in a.targets:
        check_cavity(cache, [tr_tab, va_tab])
    prep = dict(targets=tuple(a.targets), enhance=a.enhance)
    if a.overfit:
        tr_tab = tr_tab[~is_normal(tr_tab)].head(a.overfit)  # lesion images
        train_ds = SegDataset(tr_tab, cache, train=False, **prep)
        val_ds = SegDataset(tr_tab, cache, train=False, **prep)
    else:
        train_ds = SegDataset(tr_tab, cache, train=True, noise_aug=a.noise_aug, **prep)
        val_ds = SegDataset(va_tab, cache, train=False, **prep)
    tr_dl = loader(train_ds, a.batch, True, a.workers, a.seed)
    va_dl = loader(val_ds, a.batch, False, a.workers, a.seed)

    model = build_model(a.arch, a.encoder, pretrained=True, classes=len(a.targets)).to(device)
    loss_fn = BCEDiceLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    scaler = torch.amp.GradScaler(device.type, enabled=a.amp)
    # Baseline recipe (decided 2026-12-08, before any full run): lower lr when val Dice plateaus.
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=a.lr_factor,
                                                       patience=a.lr_patience, min_lr=a.min_lr)

    def train_step(b) -> float:
        x, y = b["image"].to(device), b["mask"].to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=a.amp):
            logits = model(x)
        loss = loss_fn(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        return loss.item()

    # ---------------------------------------------------------------- speed test
    if a.time_batches:
        model.train()
        it, times = iter(tr_dl), []
        for i in range(a.time_batches + 3):
            b = next(it)
            sync(device)
            t0 = time.time()
            train_step(b)
            sync(device)
            if i >= 3:  # skip warm-up batches
                times.append(time.time() - t0)
        sec = float(np.median(times))
        n_tr = len(load_split_table(man_csv, split_csv, "train"))
        epoch_s = sec * np.ceil(n_tr / a.batch) * (1 + len(va_tab) / n_tr / 3)  # val ~1/3 cost per image
        mem = (torch.mps.driver_allocated_memory() / 1e9 if device.type == "mps" else
               torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else float("nan"))
        print(f"device={device} amp={a.amp} batch={a.batch}: {sec:.2f} s/batch ({a.batch / sec:.1f} img/s), "
              f"GPU memory {mem:.1f} GB")
        print(f"estimated epoch (train {n_tr} + val {len(va_tab)}): {epoch_s / 60:.1f} min; "
              f"100 epochs = {epoch_s * 100 / 3600:.1f} h (early stopping usually ends sooner)")
        return

    # ---------------------------------------------------------------- run dir + record
    if resume:
        run_dir = a.resume
    else:
        tag = f"overfit{a.overfit}" if a.overfit else f"s{a.seed}"
        run_dir = P.derived_root / "runs" / f"{a.exp}_{a.arch}-{a.encoder}_{tag}_{datetime.now():%Y%m%d-%H%M%S}"
        run_dir.mkdir(parents=True)
        cfg = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
               "date": datetime.now().isoformat(timespec="seconds"), "device": str(device),
               "git": git_state(), "dataset": P.dataset,
               "manifest_sha256": sha256(man_csv), "split_csv": str(split_csv), "split_sha256": sha256(split_csv),
               "n_train": len(train_ds), "n_val": len(val_ds), "input_size": 512, "loss": "BCE + soft Dice (batch)",
               "optimizer": "AdamW", "lr_schedule": f"ReduceLROnPlateau(val Dice, factor {a.lr_factor}, "
               f"patience {a.lr_patience}, min_lr {a.min_lr})", "selection": "best val Dice (per image, lesion images)",
               "torch": torch.__version__, "n_params": sum(p.numel() for p in model.parameters())}
        if "demo" in P.dataset:
            cfg["note"] = "DEMO DATASET: pipeline test only, never an ulcer result (CLAUDE.md §3)"
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"run: {run_dir}\ndevice={device} train={len(train_ds)} val={len(val_ds)} seed={a.seed}")

    start, best, bad, log = 1, -1.0, 0, []
    if resume:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["opt"])
        sched.load_state_dict(resume["sched"])
        start, best, bad, log = resume["epoch"] + 1, resume["best"], resume["bad"], resume["log"]
        print(f"resumed after epoch {resume['epoch']} (best val Dice {best:.4f})")

    for ep in range(start, a.epochs + 1):
        t0 = time.time()
        model.train()
        tl = [train_step(b) for b in tr_dl]
        v = evaluate(model, va_dl, device, loss_fn, a.amp, ch=list(a.targets).index("lesion"))
        lr_now = opt.param_groups[0]["lr"]
        sched.step(v["dice"])
        row = {"epoch": ep, "lr": lr_now, "train_loss": float(np.mean(tl)), "val_loss": v["loss"], "val_dice": v["dice"],
               "val_iou": v["iou"], "val_missed": v["missed"], "val_fp_any": v["fp_any"],
               "val_fp_frac": v["fp_frac"], "sec": round(time.time() - t0, 1)}
        improved = v["dice"] > best
        if improved:
            best, bad = v["dice"], 0
            torch.save({"model": model.state_dict(), "epoch": ep, "val": v}, run_dir / "best.pt")
        else:
            bad += 1
        row["best"] = improved
        log.append(row)
        pd.DataFrame(log).to_csv(run_dir / "log.csv", index=False)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep, "best": best,
                    "bad": bad, "log": log, "config": vars(a) | {"resume": None}}, run_dir / "last.pt")
        print(f"ep {ep:3d} | lr {lr_now:.1e} | train {row['train_loss']:.4f} | val loss {v['loss']:.4f} dice {v['dice']:.4f} "
              f"iou {v['iou']:.4f} missed {v['missed']:.3f} | normal fp_any {v['fp_any']:.3f} "
              f"| {row['sec']:.0f}s{' *' if improved else ''}", flush=True)
        if bad >= a.patience:
            print(f"early stop: no val Dice improvement for {a.patience} epochs")
            break
    print(f"best val Dice {best:.4f} -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
