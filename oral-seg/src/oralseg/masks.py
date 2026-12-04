"""Polygon -> mask rasterisation and mask I/O, shared by the whole pipeline.

Conventions (fixed; change only with a new mask version):
  * Masks are drawn in the EXIF-UPRIGHT frame at full resolution, i.e. the same
    (H, W) as oralseg.io.load_image() returns. Polygons are already in that frame.
  * Lesion mask = INSTANCE labels: 0 background, 1..N one value per lesion polygon.
    Binary training target = (mask > 0). Instances drawn largest first, so a small
    lesion lying on a larger one stays visible.
  * Degenerate polygons (< 3 distinct vertices or zero area = accidental clicks) are
    dropped and counted. Self-intersecting polygons are filled as everything their
    outline encloses (even-odd filling would drop whole lobes).
  * Cavity mask = 0/1 (union of cavity polygons).
  * Stored as single-channel 8-bit lossless PNG. Never JPEG (creates invalid labels).
  * Coordinates: COCO continuous pixel coordinates; shifted by -0.5 to pixel centres
    and filled with OpenCV at 1/16-pixel precision. OpenCV includes boundary pixels,
    so masks are ~0.5 px larger all round than the exact polygon (measured in Step 4).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SHIFT = 4  # fixed-point bits for sub-pixel vertex precision


def polygons(seg) -> list[np.ndarray]:
    """Normalise a COCO segmentation to a list of (N, 2) float arrays.
    Accepts standard nested [[x,y,...], ...] and the flat [x,y,...] form of the demo JSON."""
    if isinstance(seg, dict):
        raise ValueError("RLE segmentation not supported")
    if seg and not isinstance(seg[0], (list, tuple)):
        seg = [seg]
    return [np.asarray(p, dtype=float).reshape(-1, 2) for p in seg]


def polygon_area(p: np.ndarray) -> float:
    """Exact (shoelace) area of one polygon in pixels²."""
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def is_degenerate(p: np.ndarray) -> bool:
    """< 3 distinct vertices, or a SIMPLE polygon with zero area: an accidental click.
    (Shoelace area is not valid for self-intersecting polygons — lobes can cancel to 0.)"""
    if len(np.unique(p, axis=0)) < 3:
        return True
    return self_crossings(p) == 0 and polygon_area(p) < 1.0


def self_crossings(p: np.ndarray) -> int:
    """Number of proper crossings between non-adjacent edges (0 = simple polygon)."""
    a, b = p, np.roll(p, -1, axis=0)
    n = len(p)
    if n < 4:
        return 0

    def orient(p1, p2, q):  # broadcasting cross-product sign
        return np.sign((p2[..., 0] - p1[..., 0]) * (q[..., 1] - p1[..., 1])
                       - (p2[..., 1] - p1[..., 1]) * (q[..., 0] - p1[..., 0]))

    A, B = a[:, None], b[:, None]
    C, D = a[None, :], b[None, :]
    cross = (orient(A, B, C) * orient(A, B, D) < 0) & (orient(C, D, A) * orient(C, D, B) < 0)
    i, j = np.triu_indices(n, k=2)
    keep = ~((i == 0) & (j == n - 1))  # first and last edge are adjacent
    return int(cross[i[keep], j[keep]].sum())


def _to_fixed(p: np.ndarray) -> np.ndarray:
    return np.round((p - 0.5) * (1 << SHIFT)).astype(np.int32)


def _fill_enclosed(mask: np.ndarray, p: np.ndarray, value: int) -> None:
    """Fill EVERYTHING enclosed by the outline (union of all lobes).
    Used for self-intersecting polygons, where even-odd filling drops lobes."""
    h, w = mask.shape
    x0, y0 = np.floor(p.min(0)).astype(int) - 2
    x1, y1 = np.ceil(p.max(0)).astype(int) + 3
    canvas = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.polylines(canvas, [_to_fixed(p - [x0, y0])], True, 1, lineType=cv2.LINE_8, shift=SHIFT)
    outside = canvas.copy()
    ff = np.zeros((canvas.shape[0] + 2, canvas.shape[1] + 2), np.uint8)
    cv2.floodFill(outside, ff, (0, 0), 2)  # (0,0) is in the padding, so outside the shape
    inside = outside != 2
    ys, xs = slice(max(y0, 0), min(y1, h)), slice(max(x0, 0), min(x1, w))
    sub = inside[ys.start - y0: ys.stop - y0, xs.start - x0: xs.stop - x0]
    mask[ys, xs][sub] = value


def fill(mask: np.ndarray, polys: list[np.ndarray], value: int) -> np.ndarray:
    """Fill polygons into mask in place with `value`. Points outside the image are clipped.
    Simple polygons: cv2.fillPoly. Self-intersecting: fill everything the outline encloses."""
    for p in polys:
        if self_crossings(p):
            _fill_enclosed(mask, p, value)
        else:
            cv2.fillPoly(mask, [_to_fixed(p)], int(value), lineType=cv2.LINE_8, shift=SHIFT)
    return mask


def clean(segs: list) -> tuple[list[list[np.ndarray]], int]:
    """Normalise segmentations and drop degenerate polygons. Returns (kept, n_dropped)."""
    kept, dropped = [], 0
    for seg in segs:
        ps = [p for p in polygons(seg) if not is_degenerate(p)]
        if ps:
            kept.append(ps)
        else:
            dropped += 1
    return kept, dropped


def rasterize_instances(segs: list, height: int, width: int) -> tuple[np.ndarray, list[dict], int]:
    """Draw each (non-degenerate) segmentation as its own instance (1..N, largest first).

    Returns (instance_mask uint8, per-instance info in drawing order, n_dropped_degenerate).
    info: own_px (pixels of this polygon alone), poly_area (shoelace; only meaningful when
    self_crossings == 0), self_crossings, visible_px (after overlap).
    """
    kept, dropped = clean(segs)
    assert len(kept) <= 255, "uint8 instance mask holds at most 255 instances"
    items = []
    for ps in kept:
        own = fill(np.zeros((height, width), np.uint8), ps, 1)
        items.append({"own": own, "own_px": int(own.sum()),
                      "poly_area": float(sum(polygon_area(p) for p in ps)),
                      "self_crossings": sum(self_crossings(p) for p in ps)})
    items.sort(key=lambda d: -d["own_px"])
    inst = np.zeros((height, width), np.uint8)
    for k, it in enumerate(items, start=1):
        inst[it["own"] > 0] = k
    info = [{"instance": k, "own_px": it["own_px"], "poly_area": it["poly_area"],
             "self_crossings": it["self_crossings"], "visible_px": int((inst == k).sum())}
            for k, it in enumerate(items, start=1)]
    return inst, info, dropped


def rasterize_union(segs: list, height: int, width: int) -> np.ndarray:
    m = np.zeros((height, width), np.uint8)
    for ps in clean(segs)[0]:
        fill(m, ps, 1)
    return m


# ---------------------------------------------------------------- paths + I/O
def mask_dir(derived_root: Path, kind: str, version: str = "v0") -> Path:
    assert kind in {"lesion", "cavity"}
    return Path(derived_root) / f"masks_{version}" / kind


def mask_path(derived_root: Path, kind: str, image_id: str, version: str = "v0") -> Path:
    return mask_dir(derived_root, kind, version) / f"{image_id}.png"


def save_mask(path: Path, mask: np.ndarray) -> None:
    assert mask.dtype == np.uint8 and mask.ndim == 2
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), mask, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise IOError(f"failed to write {path}")


def load_mask(path: Path) -> np.ndarray:
    """Load a label mask exactly as stored (uint8, H x W). Binary target = mask > 0."""
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    assert m.ndim == 2 and m.dtype == np.uint8, f"unexpected mask format {m.shape} {m.dtype}"
    return m
