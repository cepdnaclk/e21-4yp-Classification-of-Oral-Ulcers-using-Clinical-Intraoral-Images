"""Stage A, step 1: extract FROZEN ImageNet features once per encoder.

What it does, in plain words
  For every included image: load it upright, letterbox to 224x224, normalise, pass
  it through the pretrained network WITHOUT its last layer, and save the pooled
  feature vector. No training happens here, and there is no augmentation, so the
  same image always gives the same numbers.

Output (outside the repo):
  <derived_root>/cls/features/<encoder_version>.npz   features + image_ids
  <derived_root>/cls/features/<encoder_version>.json  the encoder interface record
These files are also what Member 3 uses for fusion.

Usage:  python scripts/extract_features.py --model resnet50
        (models: resnet50, efficientnet_b0, convnext_tiny)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from oralcls.data import ImageDataset, load_table
from oralcls.encoders import ENCODERS, build_encoder, pick_device
from oralseg.paths import load_paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(ENCODERS))
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    P = load_paths()
    table = load_table(P)
    files = [P.images_dir / p for p in table["orig_path"]]

    model, info = build_encoder(args.model)
    version = f"enc-v1-frozen-{info['timm_name'].replace('.', '-')}-{args.size}-letterbox"
    info.update(encoder_version=version, input_size=args.size, resize="letterbox_pad0_bicubic",
                frozen=True, n_images=len(files), manifest="manifest_v0", split="split_v0_demo_m2")

    device = pick_device()
    model = model.to(device)
    ds = ImageDataset(files, args.size, info["mean"], info["std"])
    dl = DataLoader(ds, batch_size=args.batch, num_workers=args.workers, shuffle=False)

    feats, t0 = [], time.time()
    with torch.no_grad():
        for i, x in enumerate(dl):
            feats.append(model(x.to(device)).float().cpu().numpy())
            if i % 10 == 0:
                print(f"  batch {i + 1}/{len(dl)}  {time.time() - t0:.0f}s", flush=True)
    F = np.concatenate(feats).astype(np.float32)
    assert F.shape == (len(files), info["feature_dim"]), F.shape
    assert np.isfinite(F).all(), "non-finite features"

    # determinism check on the first batch (eval mode must give identical outputs)
    with torch.no_grad():
        x0 = next(iter(DataLoader(ds, batch_size=4)))
        a, b = model(x0.to(device)).cpu(), model(x0.to(device)).cpu()
    assert torch.allclose(a, b, atol=1e-5), "encoder is not deterministic (eval mode?)"

    out_dir = P.derived_root / "cls" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{version}.npz", features=F,
                        image_ids=table["image_id"].to_numpy())
    (out_dir / f"{version}.json").write_text(json.dumps(info, indent=2))
    print(f"\nsaved {F.shape} features -> {out_dir / (version + '.npz')}")
    print(f"device={device}  time={time.time() - t0:.0f}s  version={version}")


if __name__ == "__main__":
    main()
