from __future__ import annotations

from typing import Any

import numpy as np


def backproject_pixel(u: float, v: float, depth: float, intrinsics: np.ndarray) -> np.ndarray:
    """Back-project a pixel into camera coordinates.

    Camera convention: x right, y down, z forward.
    """
    k = np.asarray(intrinsics, dtype=float)
    if k.shape != (3, 3):
        raise ValueError("intrinsics must have shape (3, 3)")
    if depth <= 0 or not np.isfinite(depth):
        raise ValueError("depth must be a positive finite number")
    fx, fy = k[0, 0], k[1, 1]
    cx, cy = k[0, 2], k[1, 2]
    x = (float(u) - cx) * depth / fx
    y = (float(v) - cy) * depth / fy
    return np.array([x, y, depth], dtype=float)


# ---------------------------------------------------------------------------
# Depth-map / image pixel grids
# ---------------------------------------------------------------------------
# Depth backends run on a down-scaled copy of the frame (DA3: 504 px on the
# long side; SCAL3R: 518 px plus a centre crop), so their depth maps and
# intrinsics live in *depth-map pixels* while detector boxes, masks and
# keyframes live in *image pixels*.  ``image_to_depth`` is the 3x3 matrix that
# maps homogeneous image pixels onto the depth grid; every unprojection helper
# below takes it so that the depth is sampled where the detection really is
# and the intrinsics are converted to image pixels before back-projection.
def resize_image_to_depth(image_size: tuple[int, int], depth_size: tuple[int, int]) -> np.ndarray:
    """``image_to_depth`` for a backend that resizes the *whole* image (DA3).

    Both sizes are ``(width, height)``.
    """
    (w_img, h_img), (w_d, h_d) = image_size, depth_size
    return np.array([[w_d / w_img, 0.0, 0.0], [0.0, h_d / h_img, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def intrinsics_in_image_pixels(intrinsics: np.ndarray, image_to_depth: np.ndarray) -> np.ndarray:
    """Convert intrinsics from depth-map pixels to image pixels."""
    return np.linalg.inv(np.asarray(image_to_depth, dtype=float)) @ np.asarray(intrinsics, dtype=float)


def _as_image_to_depth(image_to_depth: Any) -> np.ndarray | None:
    if image_to_depth is None:
        return None
    m = np.asarray(image_to_depth, dtype=float)
    if m.shape != (3, 3):
        raise ValueError("image_to_depth must be a 3x3 matrix")
    return m


def _bbox_in_depth_grid(
    bbox_xyxy: tuple[float, float, float, float],
    depth_shape: tuple[int, int],
    image_to_depth: Any,
) -> tuple[float, float, float, float]:
    """Detection box expressed in depth-map pixels.

    Without a mapping the box must already live on the depth grid; a box that
    reaches outside it means the two use different resolutions, which used to
    be papered over by clipping (sampling the depth of some unrelated image
    region) and is now rejected loudly.
    """
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    m = _as_image_to_depth(image_to_depth)
    if m is None:
        h, w = depth_shape
        if x2 > w + 1 or y2 > h + 1 or x1 < -1 or y1 < -1:
            raise ValueError(
                "detection box lies outside the depth map: boxes and depth map appear to "
                "use different pixel grids; pass image_to_depth"
            )
        return x1, y1, x2, y2
    p1 = m @ np.array([x1, y1, 1.0])
    p2 = m @ np.array([x2, y2, 1.0])
    return (
        min(p1[0], p2[0]), min(p1[1], p2[1]), max(p1[0], p2[0]), max(p1[1], p2[1]),
    )


def _mask_in_depth_grid(mask: np.ndarray, depth_shape: tuple[int, int], image_to_depth: Any) -> np.ndarray:
    """Nearest-neighbour look-up of an image-resolution mask on the depth grid."""
    m = _as_image_to_depth(image_to_depth)
    if m is None:
        raise ValueError(
            "depth_map and mask must have the same HxW shape; pass image_to_depth when "
            "the depth map is at a lower resolution"
        )
    if abs(m[0, 1]) > 1e-9 or abs(m[1, 0]) > 1e-9 or m[0, 0] <= 0 or m[1, 1] <= 0:
        raise ValueError("image_to_depth must be an axis-aligned scale + translation")
    h_d, w_d = depth_shape
    us = np.floor((np.arange(w_d) + 0.5 - m[0, 2]) / m[0, 0]).astype(int)
    vs = np.floor((np.arange(h_d) + 0.5 - m[1, 2]) / m[1, 1]).astype(int)
    us = np.clip(us, 0, mask.shape[1] - 1)
    vs = np.clip(vs, 0, mask.shape[0] - 1)
    return mask[vs[:, None], us[None, :]]


def _mask_to_bool(mask: Any) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError("mask must be a 2D array")
    return arr.astype(bool)


def robust_mask_depth(
    mask: Any,
    depth_map: np.ndarray,
    percentile_clip: tuple[float, float] = (5, 95),
    image_to_depth: Any = None,
) -> float:
    mask_bool = _mask_to_bool(mask)
    depth = np.asarray(depth_map, dtype=float)
    if mask_bool.shape != depth.shape:
        mask_bool = _mask_in_depth_grid(mask_bool, depth.shape, image_to_depth)
    values = depth[mask_bool]
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        raise ValueError("mask contains no valid positive depth values")
    lo, hi = np.percentile(values, percentile_clip)
    clipped = values[(values >= lo) & (values <= hi)]
    if clipped.size == 0:
        clipped = values
    return float(np.median(clipped))


def mask_centroid(mask: Any) -> tuple[float, float]:
    mask_bool = _mask_to_bool(mask)
    ys, xs = np.nonzero(mask_bool)
    if xs.size == 0:
        raise ValueError("empty mask")
    return float(xs.mean()), float(ys.mean())


def unproject_mask_centroid(
    mask: Any,
    depth_map: np.ndarray,
    intrinsics: np.ndarray,
    image_to_depth: Any = None,
) -> np.ndarray:
    """Use a mask centroid and robust median object depth to estimate object center in camera frame.

    The centroid is taken in the mask's own (image) pixels; the depth is the
    median over the mask's footprint on the depth grid.
    """
    u, v = mask_centroid(mask)
    z = robust_mask_depth(mask, depth_map, image_to_depth=image_to_depth)
    if image_to_depth is not None:
        intrinsics = intrinsics_in_image_pixels(intrinsics, image_to_depth)
    return backproject_pixel(u, v, z, intrinsics)



def _clip_bbox_xyxy(bbox_xyxy: tuple[float, float, float, float], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    h, w = shape
    x1, y1, x2, y2 = bbox_xyxy
    ix1 = max(0, min(w - 1, int(np.floor(x1))))
    iy1 = max(0, min(h - 1, int(np.floor(y1))))
    ix2 = max(ix1 + 1, min(w, int(np.ceil(x2))))
    iy2 = max(iy1 + 1, min(h, int(np.ceil(y2))))
    return ix1, iy1, ix2, iy2


def robust_bbox_depth(
    bbox_xyxy: tuple[float, float, float, float],
    depth_map: np.ndarray,
    inner_ratio: float = 0.5,
    percentile_clip: tuple[float, float] = (5, 95),
    image_to_depth: Any = None,
) -> float:
    """Estimate object depth from a bbox when a segmentation mask is unavailable.

    The central window is used by default because detector boxes often include
    background. This is less precise than mask-based unprojection, but it keeps
    DirectMe usable when SAM 2 is not installed.

    ``bbox_xyxy`` is in image pixels; ``image_to_depth`` places it on the depth
    grid (see :func:`resize_image_to_depth`).
    """
    depth = np.asarray(depth_map, dtype=float)
    if depth.ndim != 2:
        raise ValueError("depth_map must be (H, W)")
    x1, y1, x2, y2 = _bbox_in_depth_grid(bbox_xyxy, depth.shape, image_to_depth)
    x1, y1, x2, y2 = _clip_bbox_xyxy((x1, y1, x2, y2), depth.shape)
    if inner_ratio <= 0 or inner_ratio > 1:
        raise ValueError("inner_ratio must be in (0, 1]")
    if inner_ratio < 1:
        bw = x2 - x1
        bh = y2 - y1
        shrink_x = int(round(bw * (1 - inner_ratio) / 2.0))
        shrink_y = int(round(bh * (1 - inner_ratio) / 2.0))
        x1 += shrink_x
        x2 -= shrink_x
        y1 += shrink_y
        y2 -= shrink_y
        x2 = max(x2, x1 + 1)
        y2 = max(y2, y1 + 1)
    values = depth[y1:y2, x1:x2].reshape(-1)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        raise ValueError("bbox contains no valid positive depth values")
    lo, hi = np.percentile(values, percentile_clip)
    clipped = values[(values >= lo) & (values <= hi)]
    if clipped.size == 0:
        clipped = values
    return float(np.median(clipped))


def bbox_center(bbox_xyxy: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox_xyxy
    return float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)


def unproject_bbox_center(
    bbox_xyxy: tuple[float, float, float, float],
    depth_map: np.ndarray,
    intrinsics: np.ndarray,
    inner_ratio: float = 0.5,
    image_to_depth: Any = None,
) -> np.ndarray:
    """Back-project a detector bbox center using robust depth in the bbox.

    The box centre is back-projected with intrinsics in *image* pixels while
    the depth is sampled from the box's footprint on the depth grid, so the
    result is consistent with the box whatever resolution the depth backend
    used internally.
    """
    if image_to_depth is not None:
        intrinsics = intrinsics_in_image_pixels(intrinsics, image_to_depth)
    u, v = bbox_center(bbox_xyxy)
    z = robust_bbox_depth(bbox_xyxy, depth_map, inner_ratio=inner_ratio, image_to_depth=image_to_depth)
    return backproject_pixel(u, v, z, intrinsics)
