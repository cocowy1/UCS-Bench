"""Validate a seam in 512-long-side pixels. No future images or object labels."""
from __future__ import annotations

import numpy as np

from directme.geometry.poses import SE3


def _errors(xyz, uv, k, target_from_source):
    cam = target_from_source.transform_points(xyz)
    pixels = cam @ k.T
    valid = (cam[:, 2] > 1e-6) & np.isfinite(pixels).all(axis=1)
    errors = np.full(len(cam), 1e6)
    errors[valid] = np.linalg.norm(pixels[valid, :2] / pixels[valid, 2:] - uv[valid], axis=1)
    return errors


def refine(xyz, uv, k, source_from_target: SE3, mode: str, report: dict):
    """Return a replacement relative pose, or None to preserve the original."""
    import cv2

    report.update(matches=len(xyz), status="insufficient")
    if len(xyz) < 20:
        return None
    train, check = np.split(np.random.default_rng(20261217).permutation(len(xyz)),
                            [int(.65 * len(xyz))])
    before = _errors(xyz, uv, k, source_from_target.inverse())
    # Gate and fit on training data only. Keep the other matches for acceptance.
    fit = before[train]
    flagged = np.median(fit) > 15 or np.mean(fit >= 1e6) > .1
    report.update(flagged=bool(flagged), median_px=float(np.median(fit)),
                  invalid_fraction=float(np.mean(fit >= 1e6)))
    if mode == "gated" and not flagged:
        report.update(status="passed")
        return None

    report.update(status="unverified")
    ok, rot, trans, ids = cv2.solvePnPRansac(
        xyz[train], uv[train], k, None, iterationsCount=200,
        reprojectionError=5., flags=cv2.SOLVEPNP_EPNP)
    if not ok or ids is None or len(ids) < max(8, .4 * len(train)):
        return None
    pts = uv[train[ids.ravel()]]
    # Reject features confined to a tiny region or a single line.
    area = cv2.contourArea(cv2.convexHull(pts.astype(np.float32)))
    report.update(inliers=len(ids), hull_px2=area)
    if area < .01 * 512**2 or not np.isfinite(np.r_[rot.ravel(), trans.ravel()]).all():
        return None
    estimate = SE3.from_rotation_translation(cv2.Rodrigues(rot)[0], trans)
    after = _errors(xyz[check], uv[check], k, estimate)
    old = before[check]
    report.update(check_before_px=float(np.median(old)), check_after_px=float(np.median(after)))
    if (np.median(after) > 10 or np.median(after) + 1 >= .7 * np.median(old)
            or np.mean(after >= 1e6) > np.mean(old >= 1e6)
            or np.percentile(after, 90) > np.percentile(old, 90)):
        return None
    report.update(status="corrected")
    return estimate.inverse()


def _features(frame, intrinsics, image_to_depth):
    import cv2

    image = frame.image
    if image is None and frame.image_path:
        image = cv2.imread(str(frame.image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    image = np.asarray(image)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    height, width = image.shape
    size = np.rint(np.array([width, height]) * 512 / max(width, height)).astype(int)
    small = cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA)
    points, desc = cv2.SIFT_create(nfeatures=700).detectAndCompute(small, None)
    if len(points) < 20:
        return None
    sx, sy = np.array([width, height]) / size
    pixels = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]])
    to_depth = pixels if image_to_depth is None else image_to_depth @ pixels
    k = np.linalg.solve(to_depth, intrinsics)
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        return None
    xy = np.array([pt.pt for pt in points])
    rect = frame.metadata.get("valid_region_xyxy")
    if rect is not None:
        x0, y0, x1, y1 = rect
        u, v = (np.c_[xy, np.ones(len(xy))] @ pixels.T)[:, :2].T
        keep = (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
        from .valid_region_mask import region_grid
        grid = region_grid(frame.metadata)
        if grid is not None:
            x, y = np.rint([u,v]).astype(int)
            keep &= (x < x1) & (y < y1)
            keep[keep] = grid[y[keep], x[keep]]
        if keep.sum() < 20:
            return None
        xy, desc = xy[keep], desc[keep]
    return xy, desc, to_depth, k


def correct_seam(previous, current, first: SE3, mode, report, max_jump):
    """Estimate current camera in world coordinates from the last accepted depth."""
    import cv2

    report.update(mode=mode, status="insufficient")
    if previous.depth is None or previous.intrinsics is None or current.intrinsics is None:
        return None
    try:
        left = _features(previous.frame, previous.intrinsics, previous.image_to_depth)
        right = _features(current.frame, current.intrinsics, current.image_to_depth)
        if left is None or right is None:
            return None
        x, d1, h, k1 = left
        y, d2, _, k2 = right

        def pairs(a, b):
            return {(i.queryIdx, i.trainIdx) for i, j in cv2.BFMatcher().knnMatch(a, b, k=2)
                    if i.distance < .70 * j.distance}

        matches = sorted(pairs(d1, d2) & {(j, i) for i, j in pairs(d2, d1)})
        report.update(matches=len(matches))
        if len(matches) < 20:
            return None
        i, j = np.asarray(matches).T
        src = np.c_[x[i], np.ones(len(i))]
        u, v = np.rint((src @ h.T)[:, :2]).astype(int).T
        height, width = previous.depth.shape
        ok = (u >= 0) & (v >= 0) & (u < width) & (v < height)
        z = previous.depth[v.clip(0, height-1), u.clip(0, width-1)]
        ok &= np.isfinite(z) & (z > 0)
        xyz = np.linalg.solve(k1, src[ok].T).T * z[ok, None]
        relative = previous.world_pose.inverse() @ first
        new = refine(xyz, y[j[ok]], k2, relative, mode, report)
        if new is not None:
            if np.linalg.norm(new.translation) > max_jump:
                report.update(status="unsafe_jump")
                return None
            return previous.world_pose @ new
    except (cv2.error, np.linalg.LinAlgError, ValueError) as exc:
        report.update(status="invalid_input", reason=type(exc).__name__)
    return None
