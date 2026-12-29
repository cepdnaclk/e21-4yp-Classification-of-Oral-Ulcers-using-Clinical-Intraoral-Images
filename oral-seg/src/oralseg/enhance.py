"""Classical enhancement candidates (CLAUDE.md §8 PRE-02..04). None is part of the baseline.

All take and return uint8 RGB. Everything except high_pass_only works on the LAB lightness
channel only, so the colour channels (a, b), which are diagnostic, are left alone.
Parameters are conventional starting values, not tuned.
"""
from __future__ import annotations

import cv2
import numpy as np


def to_lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)  # L 0..100


def _with_lightness(rgb: np.ndarray, fn) -> np.ndarray:
    """Apply fn to lightness as uint8; add only the CHANGE back, to avoid rounding losses."""
    lab = to_lab(rgb)
    L8 = np.clip(np.rint(lab[..., 0] * 2.55), 0, 255).astype(np.uint8)
    lab[..., 0] = np.clip(lab[..., 0] + (fn(L8).astype(np.float32) - L8) / 2.55, 0, 100)
    return np.clip(np.rint(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255), 0, 255).astype(np.uint8)


def high_pass_only(rgb, sigma=3.0):
    """Demonstration only: edges + noise on grey. Not a candidate for training."""
    f = rgb.astype(np.float32)
    return np.clip(f - cv2.GaussianBlur(f, (0, 0), sigma) + 128, 0, 255).astype(np.uint8)


def sharpen(rgb, sigma=2.0, amount=0.7):
    """Unsharp mask: original + amount * high-pass."""
    def fn(L):
        f = L.astype(np.float32)
        return np.clip(f + amount * (f - cv2.GaussianBlur(f, (0, 0), sigma)), 0, 255)
    return _with_lightness(rgb, fn)


def clahe(rgb, clip=2.0, grid=8):
    return _with_lightness(rgb, cv2.createCLAHE(clip, (grid, grid)).apply)


def gamma_to_mean(rgb, target=0.5, limit=2.0):
    """Brighten or darken so mean lightness moves towards target. Gamma is capped at limit."""
    def fn(L):
        x = L.astype(np.float32) / 255
        g = np.clip(np.log(target) / np.log(np.clip(x.mean(), 1e-3, 0.999)), 1 / limit, limit)
        return 255 * x ** g
    return _with_lightness(rgb, fn)


def denoise_gaussian(rgb, sigma=1.0):
    return _with_lightness(rgb, lambda L: cv2.GaussianBlur(L, (0, 0), sigma))


def denoise_median(rgb, k=3):
    return _with_lightness(rgb, lambda L: cv2.medianBlur(L, k))


def denoise_bilateral(rgb, d=7, sigma_color=25, sigma_space=5):
    """Smooths flat areas but keeps strong edges."""
    return _with_lightness(rgb, lambda L: cv2.bilateralFilter(L, d, sigma_color, sigma_space))


METHODS = {
    "original": lambda x: x,
    "high-pass ONLY": high_pass_only,
    "sharpen": sharpen,
    "clahe": clahe,
    "gamma": gamma_to_mean,
    "gaussian": denoise_gaussian,
    "median": denoise_median,
    "bilateral": denoise_bilateral,
}


def measure(rgb: np.ndarray, ref: np.ndarray) -> dict:
    """Relative indicators, NOT quality scores: sharpness rises with noise as well as detail."""
    lab, lab0 = to_lab(rgb), to_lab(ref)
    L = lab[..., 0]
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    return {
        "sharpness": float(cv2.Laplacian(L, cv2.CV_32F).var()),
        "noise": float(np.sqrt(np.pi / 2) / 6 * np.abs(cv2.filter2D(L, -1, k)[1:-1, 1:-1]).mean()),  # Immerkaer 1996
        "lightness": float(L.mean()),
        "colour_change": float(np.linalg.norm(lab[..., 1:] - lab0[..., 1:], axis=-1).mean()),
    }
