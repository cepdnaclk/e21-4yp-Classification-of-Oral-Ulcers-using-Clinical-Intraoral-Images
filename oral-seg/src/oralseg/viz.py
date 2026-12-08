"""Overlay rendering for visual QC. Output is for human eyes only (never a training input).

Colours (RGB): lesion fill red (semi-transparent) + yellow edge + instance number,
oral cavity edge green. Image and masks are downscaled together (image INTER_AREA,
masks NEAREST) BEFORE drawing, so edges stay crisp and drawing is fast.
"""
from __future__ import annotations

import cv2
import numpy as np

RED, YELLOW, GREEN, WHITE, BLACK = (255, 40, 40), (255, 230, 0), (0, 230, 0), (255, 255, 255), (0, 0, 0)


def _downscale(img: np.ndarray, lesion: np.ndarray, cavity: np.ndarray, max_side: int):
    h, w = lesion.shape
    assert img.shape[:2] == (h, w) == cavity.shape, f"size mismatch img{img.shape[:2]} les{lesion.shape} cav{cavity.shape}"
    s = min(1.0, max_side / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return (cv2.resize(img, size, interpolation=cv2.INTER_AREA),
            cv2.resize(lesion, size, interpolation=cv2.INTER_NEAREST),
            cv2.resize(cavity, size, interpolation=cv2.INTER_NEAREST))


def overlay(img: np.ndarray, lesion: np.ndarray, cavity: np.ndarray, max_side: int = 900, alpha: float = 0.35):
    """Return (small_original, overlay) RGB uint8 arrays of the same size."""
    im, les, cav = _downscale(img, lesion, cavity, max_side)
    out = im.copy()
    fg = les > 0
    out[fg] = ((1 - alpha) * out[fg] + alpha * np.array(RED)).astype(np.uint8)
    t = max(2, round(max(out.shape[:2]) / 450))

    cnts, _ = cv2.findContours((cav > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, GREEN, t)
    for k in np.unique(les[les > 0]):
        mk = (les == k).astype(np.uint8)
        cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, YELLOW, t)
        ys, xs = np.nonzero(mk)
        org = (int(xs.mean()), int(ys.mean()))
        cv2.putText(out, str(int(k)), org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, BLACK, 4, cv2.LINE_AA)
        cv2.putText(out, str(int(k)), org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2, cv2.LINE_AA)
    return im, out


def prediction_panel(img: np.ndarray, ref: np.ndarray, pred: np.ndarray, title: str,
                     max_side: int = 900, alpha: float = 0.40) -> np.ndarray:
    """[original | prediction] for Step 9 error review.
    Prediction = red fill; reference (clinician mask) = yellow outline."""
    im, rf, pr = _downscale(img, ref.astype(np.uint8), pred.astype(np.uint8), max_side)
    out = im.copy()
    fg = pr > 0
    out[fg] = ((1 - alpha) * out[fg] + alpha * np.array(RED)).astype(np.uint8)
    t = max(2, round(max(out.shape[:2]) / 450))
    cnts, _ = cv2.findContours((rf > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, YELLOW, t)
    gap = np.full((im.shape[0], 8, 3), 255, np.uint8)
    body = np.hstack([im, gap, out])
    bar = np.full((40, body.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, title, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 1, cv2.LINE_AA)
    return np.vstack([bar, body])


def panel(img: np.ndarray, lesion: np.ndarray, cavity: np.ndarray, title: str, max_side: int = 900) -> np.ndarray:
    """Side-by-side [original | overlay] with a title bar. RGB uint8."""
    a, b = overlay(img, lesion, cavity, max_side)
    gap = np.full((a.shape[0], 8, 3), 255, np.uint8)
    body = np.hstack([a, gap, b])
    bar = np.full((40, body.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, title, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 1, cv2.LINE_AA)
    return np.vstack([bar, body])
