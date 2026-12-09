"""Stage B: FINE-TUNE an ImageNet-pretrained encoder for one task.

Tasks
  l1    healthy / benign / suspicious     (all images)
  l2    opmd / oca                        (TRUE suspicious images only)
  flat  healthy / benign / opmd / oca     (comparison)

How training works, in plain words
  1. Start from ImageNet weights; replace the last layer with one for our classes.
  2. Epochs 1..freeze: train ONLY the new last layer (the backbone is frozen), so
     the random new layer does not damage the pretrained features.
  3. Then unfreeze everything; the backbone learns 10x more slowly than the head.
  4. Loss = class-weighted cross-entropy (weights from TRAINING counts), so rare
     classes such as OCA count more.
  5. After each epoch, score the VALIDATION set (macro F1). Keep only the best
     checkpoint; stop when it has not improved for `patience` epochs.
  Augmentation (training only, --aug on): flip, small rotation/shift/zoom, mild colour change.
  --aug off / --weighted off switch augmentation / class weighting off for ablations.
  Logged every epoch: train loss + accuracy, validation loss + accuracy + macro F1 + per-class recall.

Outputs in <derived_root>/cls/runs/<run_id>/: config.json, history.csv,
best.pt (only the best), preds_val.csv (validation probabilities of the best model),
preds_val_all.csv (best model on ALL validation images, used for routing).

Usage: python scripts/train.py --model resnet50 --task l1 --aug on --weighted on --seed 0
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import time

import numpy as np
import pandas as pd
import timm
import torch
import torchvision.transforms.v2 as T
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from oralcls.data import FLAT_CLASSES, L1_CLASSES, L2_CLASSES, CachedImages, cache_paths, load_table
from oralcls.encoders import ENCODERS, pick_device
from oralseg.paths import load_paths

TASKS = {"l1": ("l1", L1_CLASSES), "l2": ("l2", L2_CLASSES), "flat": ("flat", FLAT_CLASSES)}


def seed_all(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def predict(model, dl, device, loss_fn=None):
    """Probabilities, labels and (if loss_fn given) mean loss, in eval mode."""
    model.eval()
    probs, ys, tot, n = [], [], 0.0, 0
    with torch.no_grad():
        for x, y in dl:
            logits = model(x.to(device))
            if loss_fn is not None:
                tot += loss_fn(logits, y.to(device)).item() * len(y)
                n += len(y)
            probs.append(torch.softmax(logits, 1).float().cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys), (tot / n if n else float("nan"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(ENCODERS))
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--freeze-epochs", type=int, default=2)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3, help="head learning rate; backbone gets lr/10")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--aug", choices=["on", "off"], default="on", help="training augmentation")
    ap.add_argument("--weighted", choices=["on", "off"], default="on", help="class-weighted loss")
    ap.add_argument("--keep-ckpt", action="store_true", help="keep best.pt after the run (saves disk if omitted)")
    ap.add_argument("--force", action="store_true", help="re-run even if this run already finished")
    a = ap.parse_args()
    seed_all(a.seed)

    P = load_paths()
    col, classes = TASKS[a.task]
    t = load_table(P)
    if a.task == "l2":
        t = t[t["l1"] == "suspicious"]
    cache_file, id_file = cache_paths(P, a.size)
    rowmap = pd.read_csv(id_file, dtype={"image_id": str}).set_index("image_id")["row"]
    t = t.assign(row=t["image_id"].map(rowmap), y=t[col].map({c: i for i, c in enumerate(classes)}))
    assert t["row"].notna().all() and t["y"].notna().all()
    tr, va = t[t.split == "train"], t[t.split == "val"]

    counts = np.bincount(tr["y"].astype(int), minlength=len(classes))
    weights = len(tr) / (len(classes) * counts)                       # inverse frequency
    if a.weighted == "off":
        weights = np.ones(len(classes))
    run_id = f"{a.task}_{a.model}_aug{int(a.aug == 'on')}_w{int(a.weighted == 'on')}_s{a.seed}_{a.size}"
    out = P.derived_root / "cls" / "runs" / run_id
    done_cfg = out / "config.json"
    if done_cfg.exists() and "best_epoch" in json.loads(done_cfg.read_text()) and not a.force:
        print(f"skip {run_id}: already finished (use --force to re-run)")
        return
    out.mkdir(parents=True, exist_ok=True)

    name = ENCODERS[a.model]
    model = timm.create_model(name, pretrained=True, num_classes=len(classes), drop_rate=0.2)
    cfg = model.pretrained_cfg
    mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
    device = pick_device()
    model.to(device)

    aug = T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
    ])
    if a.aug == "off":
        aug = None
    ds_tr = CachedImages(cache_file, tr["row"].to_numpy(int), tr["y"].to_numpy(int), mean, std, aug)
    ds_va = CachedImages(cache_file, va["row"].to_numpy(int), va["y"].to_numpy(int), mean, std)
    g = torch.Generator().manual_seed(a.seed)
    dl_tr = DataLoader(ds_tr, a.batch, shuffle=True, num_workers=a.workers, generator=g,
                       persistent_workers=a.workers > 0, drop_last=True)
    dl_va = DataLoader(ds_va, a.batch, shuffle=False, num_workers=a.workers,
                       persistent_workers=a.workers > 0)

    head = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": backbone, "lr": a.lr / 10}, {"params": head, "lr": a.lr}],
                            weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    config = {**vars(a), "run_id": run_id, "timm_name": name, "classes": classes,
              "class_weights": weights.round(4).tolist(), "n_train": len(tr), "n_val": len(va),
              "train_counts": counts.tolist(), "mean": list(mean), "std": list(std),
              "split": "split_v0_demo_m2", "git_commit": git_commit(),
              "torch": torch.__version__, "timm": timm.__version__, "device": str(device)}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"{run_id}: train={len(tr)} val={len(va)} counts={counts.tolist()} "
          f"weights={weights.round(2).tolist()} device={device}")

    best, best_ep, hist = -1.0, -1, []
    for ep in range(1, a.epochs + 1):
        frozen = ep <= a.freeze_epochs
        for p in backbone:
            p.requires_grad_(not frozen)
        if frozen:
            # head-only warm-up: backbone fully frozen, incl. BatchNorm running statistics
            model.eval()
            model.get_classifier().train()
        else:
            model.train()
        t0, tot, n, correct = time.time(), 0.0, 0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            tot, n = tot + loss.item() * len(y), n + len(y)
            correct += (logits.argmax(1) == y).sum().item()
        sched.step()

        probs, ys, val_loss = predict(model, dl_va, device, loss_fn)
        pred = probs.argmax(1)
        f1 = f1_score(ys, pred, average="macro", labels=list(range(len(classes))), zero_division=0)
        acc = float((pred == ys).mean())
        rec = [float((pred[ys == k] == k).mean()) if (ys == k).any() else float("nan")
               for k in range(len(classes))]
        hist.append({"epoch": ep, "frozen": frozen, "train_loss": tot / n, "val_loss": val_loss,
                     "train_acc": correct / n, "val_acc": acc, "val_macro_f1": f1,
                     **{f"recall_{c}": r for c, r in zip(classes, rec)}})
        flag = ""
        if f1 > best:
            best, best_ep, flag = f1, ep, "  * best"
            torch.save(model.state_dict(), out / "best.pt")
            va.assign(**{f"p_{c}": probs[:, k] for k, c in enumerate(classes)})[
                ["image_id", "patient_id", "device", col] + [f"p_{c}" for c in classes]
            ].to_csv(out / "preds_val.csv", index=False)
        print(f"ep {ep:>2} {'F' if frozen else ' '} loss {tot / n:.3f}  val loss {val_loss:.3f}  "
              f"val acc {acc:.3f}  val macroF1 {f1:.3f}  "
              f"recall {' '.join(f'{c}={r:.2f}' for c, r in zip(classes, rec))}  "
              f"{time.time() - t0:.0f}s{flag}", flush=True)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        if ep - best_ep >= a.patience and not frozen:
            print(f"early stop: no improvement for {a.patience} epochs")
            break

    # Predictions of the best model on ALL validation images (needed for routing:
    # Level 2 must also score images that Level 1 wrongly sends to it).
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    allva = load_table(P)
    allva = allva[allva.split == "val"].assign(row=lambda d: d["image_id"].map(rowmap))
    ds_all = CachedImages(cache_file, allva["row"].to_numpy(int), np.zeros(len(allva), int), mean, std)
    probs_all, _, _ = predict(model, DataLoader(ds_all, a.batch, num_workers=0), device)
    allva.assign(**{f"p_{c}": probs_all[:, k] for k, c in enumerate(classes)})[
        ["image_id", "patient_id", "device", "flat", "l1", "l2"] + [f"p_{c}" for c in classes]
    ].to_csv(out / "preds_val_all.csv", index=False)

    if not a.keep_ckpt:
        (out / "best.pt").unlink()          # predictions are saved; free ~100 MB of disk
    config.update(best_val_macro_f1=round(best, 4), best_epoch=best_ep)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"done {run_id}: best val macro F1 {best:.3f} at epoch {best_ep}")


if __name__ == "__main__":
    main()
