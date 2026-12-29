"""Single source of truth for data locations.

Every script gets paths from here, never from hard-coded strings, so the same code
runs unchanged on the demo data and on the real ulcer data.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "paths.yaml"


@dataclass(frozen=True)
class Paths:
    dataset: str
    images_dir: Path
    annotations_json: Path | None  # None until annotations exist
    imagewise_csv: Path
    patientwise_csv: Path
    derived_root: Path

    def check(self, need_annotations: bool = True) -> None:
        """Fail loudly if raw inputs are missing or data would land inside the repo.

        need_annotations=False: for steps that run before the annotations arrive.
        """
        if need_annotations and self.annotations_json is None:
            raise FileNotFoundError("raw.annotations_json is not set in configs/paths.yaml; this step needs annotations.")
        inputs = (self.images_dir, self.annotations_json, self.imagewise_csv, self.patientwise_csv)
        missing = [str(p) for p in inputs if p is not None and not p.exists()]
        if missing:
            raise FileNotFoundError("Missing raw inputs:\n  " + "\n  ".join(missing))
        for name in ("images_dir", "annotations_json", "imagewise_csv", "patientwise_csv", "derived_root"):
            p = getattr(self, name)
            if p is not None and p.is_relative_to(REPO_ROOT):
                raise ValueError(f"{name}={p} is inside the repo; data must live outside it (CLAUDE.md §5).")


def load_paths(config: str | Path | None = None) -> Paths:
    """config, else $ORALSEG_PATHS (e.g. a synthetic test dataset), else configs/paths.yaml."""
    config = Path(config or os.environ.get("ORALSEG_PATHS") or DEFAULT_CONFIG)
    if not config.exists():
        raise FileNotFoundError(f"{config} not found. Copy configs/paths.example.yaml to configs/paths.yaml.")
    cfg = yaml.safe_load(config.read_text())

    def p(s: str) -> Path:
        return Path(s).expanduser().resolve()

    raw = cfg["raw"]
    return Paths(
        dataset=cfg["dataset"],
        images_dir=p(raw["images_dir"]),
        annotations_json=p(raw["annotations_json"]) if raw.get("annotations_json") else None,
        imagewise_csv=p(raw["imagewise_csv"]),
        patientwise_csv=p(raw["patientwise_csv"]),
        derived_root=p(cfg["derived_root"]),
    )


DATASETS_CONFIG = REPO_ROOT / "configs" / "datasets.yaml"


def load_dataset_cfg(name: str, config: str | Path = DATASETS_CONFIG) -> dict:
    """Settings for one dataset from configs/datasets.yaml (category column, split labels...)."""
    cfg = yaml.safe_load(Path(config).read_text()) or {}
    if name not in cfg:
        raise KeyError(f"dataset {name!r} has no block in {config}; add one before running.")
    d = dict(cfg[name])
    d.setdefault("category_col", "level1_label")
    d.setdefault("split_label_col", d["category_col"])
    d.setdefault("review_note", "")
    assert d.get("split_severity"), f"{name}: split_severity must be set in {config}"
    return d
