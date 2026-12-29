"""Experiment recipes from configs/experiments.yaml: baseline + exactly one change."""
from __future__ import annotations

from pathlib import Path

import yaml

from oralseg.paths import REPO_ROOT

EXPERIMENTS_CONFIG = REPO_ROOT / "configs" / "experiments.yaml"
BASELINE_ID = "SEG-01"


def load_experiments(config: str | Path = EXPERIMENTS_CONFIG) -> dict[str, dict]:
    """id -> {recipe, change, question, blocked}. Fails if an experiment changes more than one thing."""
    cfg = yaml.safe_load(Path(config).read_text())
    base = cfg["baseline"]
    out = {}
    for eid, e in cfg["experiments"].items():
        change = e["change"]
        unknown = set(change) - set(base)
        assert not unknown, f"{eid}: unknown settings {sorted(unknown)}"
        blocked = e.get("blocked", "")
        want = 0 if eid == BASELINE_ID or blocked else 1
        assert len(change) == want, f"{eid}: must change exactly {want} setting(s), changes {sorted(change)}"
        assert all(base[k] != v for k, v in change.items()), f"{eid}: change is identical to the baseline"
        recipe = {**base, **change}
        if recipe["arch"] == "small_unet":
            recipe["encoder"] = "none"
        out[eid] = {"recipe": recipe, "change": change, "question": e["question"], "blocked": blocked}
    return out
