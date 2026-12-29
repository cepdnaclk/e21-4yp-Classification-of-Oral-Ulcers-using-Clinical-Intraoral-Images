"""Speed and GPU memory of every planned architecture, on RANDOM data (no patient images).

Run: CUDA_VISIBLE_DEVICES=<freest GPU> python scripts/bench_models.py
Timings are rough while other people use the GPUs; memory and parameter counts are exact.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oralseg.experiments import load_experiments  # noqa: E402
from oralseg.model import BCEDiceLoss, build_model  # noqa: E402

BATCH, SIZE, STEPS, WARMUP = 8, 512, 12, 3


def main() -> None:
    dev = torch.device("cuda")
    print(f"{torch.cuda.get_device_name(0)} | batch {BATCH} | {SIZE}x{SIZE} | mixed precision")
    print(f"{'exp':8s} {'model':28s} {'params M':>8s} {'GB':>5s} {'train ms/batch':>14s} {'predict ms/image':>16s}")
    seen = set()
    for eid, e in load_experiments().items():
        r = e["recipe"]
        key = (r["arch"], r["encoder"], len(r["targets"]))
        if key in seen or e["blocked"]:
            continue
        seen.add(key)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = build_model(r["arch"], r["encoder"], pretrained=False, classes=len(r["targets"])).to(dev)
        opt, loss_fn, scaler = torch.optim.AdamW(model.parameters(), lr=1e-4), BCEDiceLoss(), torch.amp.GradScaler("cuda")
        x = torch.randn(BATCH, 3, SIZE, SIZE, device=dev)
        y = (torch.rand(BATCH, len(r["targets"]), SIZE, SIZE, device=dev) > 0.9).float()
        t = []
        for _ in range(STEPS):
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
            loss = loss_fn(out.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            t.append(time.time() - t0)
        assert out.shape == y.shape and torch.isfinite(loss), f"{eid}: bad output"
        mem = torch.cuda.max_memory_reserved() / 1e9
        model.eval()
        p = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for _ in range(STEPS):
                torch.cuda.synchronize()
                t0 = time.time()
                model(x[:1])
                torch.cuda.synchronize()
                p.append(time.time() - t0)
        n = sum(q.numel() for q in model.parameters()) / 1e6
        print(f"{eid:8s} {r['arch'] + ' / ' + r['encoder']:28s} {n:8.1f} {mem:5.1f} "
              f"{1000 * np.median(t[WARMUP:]):14.0f} {1000 * np.median(p[WARMUP:]):16.0f}", flush=True)
        del model, opt, x, y, out, loss


if __name__ == "__main__":
    main()
