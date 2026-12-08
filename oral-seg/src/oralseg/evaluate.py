"""Step 9: evaluation metrics at ORIGINAL resolution — dataset-independent.

Rules (CLAUDE.md §5 Reporting):
  * Dice/IoU/HD95 per image on lesion images only, then averaged (never pooled).
  * Normal images: false positives reported separately.
  * Lesion-level detection uses the instance ids from Step 4 masks.
  * Confidence intervals: bootstrap over PATIENTS (images of a patient are not independent).
  * Threshold fixed at 0.5 (oralseg.metrics.THRESHOLD); never tuned on test.
"""
from __future__ import annotations

import albumentations as A
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from oralseg.data import letterbox
from oralseg.metrics import THRESHOLD


# ---------------------------------------------------------------- undo letterbox
def content_box(cache_h: int, cache_w: int, size: int = 512) -> tuple[int, int, int, int]:
    """(y0, y1, x0, x1) of the real image inside the letterboxed square.

    Found by running the SAME letterbox transform on an all-ones mask, so it can never
    drift from what the dataset actually did.
    """
    ones = np.ones((cache_h, cache_w), np.uint8)
    m = A.Compose(letterbox(size))(image=np.zeros((cache_h, cache_w, 3), np.uint8), mask=ones)["mask"]
    ys, xs = np.nonzero(m)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def to_original(prob: np.ndarray, box: tuple[int, int, int, int], orig_h: int, orig_w: int) -> np.ndarray:
    """Letterboxed probability map -> probability map at original (upright) resolution.

    Probabilities are continuous, so bilinear resizing is correct here; thresholding
    happens AFTER resizing (resizing a binary mask would need nearest instead).
    """
    y0, y1, x0, x1 = box
    return cv2.resize(prob[y0:y1, x0:x1].astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------- metrics
def _boundary(m: np.ndarray) -> np.ndarray:
    er = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return m & ~er.astype(bool)


def hd95(pred: np.ndarray, ref: np.ndarray) -> float:
    """95th-percentile symmetric Hausdorff distance in pixels (MONAI convention:
    max of the two directed 95th percentiles). NaN if either mask is empty."""
    if not pred.any() or not ref.any():
        return float("nan")
    ys, xs = np.nonzero(pred | ref)
    y0, y1, x0, x1 = ys.min(), ys.max() + 2, xs.min(), xs.max() + 2  # +1 margin, exact: all points inside
    y0, x0 = max(0, y0 - 1), max(0, x0 - 1)
    p, r = pred[y0:y1, x0:x1], ref[y0:y1, x0:x1]
    bp, br = _boundary(p), _boundary(r)
    d_to_r = distance_transform_edt(~br)[bp]
    d_to_p = distance_transform_edt(~bp)[br]
    return float(max(np.percentile(d_to_r, 95), np.percentile(d_to_p, 95)))


def largest_component(m: np.ndarray) -> int:
    if not m.any():
        return 0
    n, _, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return int(stats[1:, cv2.CC_STAT_AREA].max())


def score_image(pred: np.ndarray, inst: np.ndarray) -> tuple[dict, list[dict]]:
    """pred: bool HxW at original resolution. inst: reference instance mask (0 bg, 1..N).

    Returns (image row, lesion rows)."""
    ref = inst > 0
    n_pix = pred.size
    pp, rp = int(pred.sum()), int(ref.sum())
    diag = float(np.hypot(*pred.shape))
    if rp == 0:  # normal image: false positives only
        big = largest_component(pred)
        return {"has_lesion": False, "pred_px": pp, "ref_px": 0, "fp_any": pp > 0,
                "fp_frac": pp / n_pix, "fp_largest_px": big, "fp_largest_pct": 100 * big / n_pix}, []
    tp = int((pred & ref).sum())
    h = hd95(pred, ref)
    row = {"has_lesion": True, "pred_px": pp, "ref_px": rp, "ref_pct": 100 * rp / n_pix,
           "dice": 2 * tp / (pp + rp), "iou": tp / (pp + rp - tp), "hd95_px": h,
           "hd95_pct_diag": 100 * h / diag if h == h else float("nan"), "empty_pred": pp == 0}
    lesions = []
    for k in np.unique(inst[inst > 0]):
        lk = inst == k
        a = int(lk.sum())
        cov = int((pred & lk).sum())
        lesions.append({"instance": int(k), "lesion_px": a, "lesion_pct": 100 * a / n_pix,
                        "covered_frac": cov / a, "detected": cov > 0})
    return row, lesions


# ---------------------------------------------------------------- statistics
def bootstrap_ci(df: pd.DataFrame, col: str, group: str = "patient_id", n: int = 1000,
                 seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean of `col` over rows, with a 95% CI from resampling PATIENTS with replacement."""
    d = df[[group, col]].dropna()
    if d.empty:
        return float("nan"), float("nan"), float("nan")
    g = d.groupby(group)[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n, len(g)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(s.sum() / c.sum()), float(lo), float(hi)


def size_bins(values: pd.Series) -> list[float]:
    """Tertile cut-offs. Compute them on TRAINING lesions, then apply to val/test."""
    q = values.quantile([1 / 3, 2 / 3]).tolist()
    return [-np.inf, q[0], q[1], np.inf]


SIZE_LABELS = ["small", "medium", "large"]


def predict_threshold(prob: np.ndarray) -> np.ndarray:
    return prob > THRESHOLD
