"""Step 1 sanity check: environment, paths, and that data is not tracked by Git.

Prints counts only — never file contents (CLAUDE.md §5).
Run: .venv/bin/python scripts/check_setup.py
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oralseg.paths import REPO_ROOT, load_paths  # noqa: E402


def main() -> None:
    import cv2
    import segmentation_models_pytorch as smp
    import torch

    print(f"python {sys.version.split()[0]} | torch {torch.__version__} | smp {smp.__version__} | cv2 {cv2.__version__}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print(f"CUDA available: {torch.cuda.is_available()} ({torch.cuda.device_count()} GPUs, torch built for CUDA {torch.version.cuda})")

    paths = load_paths()
    paths.check(need_annotations=False)
    n_img = sum(1 for f in paths.images_dir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"dataset: {paths.dataset}")
    print(f"images:  {n_img} files in {paths.images_dir}")
    print(f"annotations: {paths.annotations_json or 'not set yet'}")
    print(f"derived: {paths.derived_root} (created)")
    paths.derived_root.mkdir(parents=True, exist_ok=True)

    tracked = subprocess.run(
        ["git", "ls-files", "--", "."], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    bad_ext = {".jpg", ".jpeg", ".png", ".json", ".csv", ".xlsx", ".npy", ".pt", ".pth"}
    bad = [t for t in tracked if Path(t).suffix.lower() in bad_ext]
    assert not bad, f"Data-like files tracked by Git: {bad}"
    print("git: no data-like files tracked under oral-seg/")
    print("OK")


if __name__ == "__main__":
    main()
