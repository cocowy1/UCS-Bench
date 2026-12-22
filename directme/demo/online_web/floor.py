"""Estimate a display-only floor plane in camera-initialized map coordinates."""
import numpy as np


def estimate_floor(points, path):
    if len(points) < 100 or not path:
        return None
    rng = np.random.default_rng(42)
    xyz = np.asarray(points, dtype=float)[:, :3]
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if len(xyz) < 100:
        return None
    if len(xyz) > 2400:
        xyz = xyz[rng.choice(len(xyz), 2400, replace=False)]
    camera = np.asarray(path)
    center = np.median(camera, axis=0)
    size = np.median(np.linalg.norm(xyz-center, axis=1))
    tol = max(size * .025, 1e-5)
    # The first camera has +Y down. Prefer broad lower-envelope planes
    # below the trajectory and reject walls and narrow linear structures.
    a, b, c = xyz[rng.integers(len(xyz), size=(3, 480))]
    normals = np.cross(b-a, c-a)
    normals *= np.sign(normals[:, 1:2]) / np.maximum(
        np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    heights = np.sum((a-center)*normals, axis=1)
    valid = (normals[:, 1] > .45) & (heights > .23*size)
    if not valid.any():
        return None
    normals, heights = normals[valid], heights[valid]
    errors = np.einsum("ij,kj->ik", xyz-center, normals) - heights
    support = (np.abs(errors) < tol).mean(axis=0)
    below = (errors > 2*tol).mean(axis=0)
    score = support * (.55 + .45*normals[:, 1]) - 1.8*below
    best = score.argmax()
    if score[best] < .075:
        return None
    surface = xyz[np.abs(errors[:, best]) < tol]
    origin = surface.mean(axis=0)
    _, widths, axes = np.linalg.svd(surface-origin, full_matrices=False)
    if widths[1] < size * .08 * np.sqrt(len(surface)):
        return None
    down = axes[-1] * np.sign(axes[-1, 1])
    offset = float(origin @ down)
    if down[1] < .45 or np.max(camera @ down) >= offset:
        return None
    right = np.cross(down, [0, 0, 1])
    right /= np.linalg.norm(right)
    return dict(basis=[right.tolist(), down.tolist(), np.cross(right, down).tolist()],
                offset=offset, angle=round(float(np.degrees(np.arccos(np.clip(down[1], -1, 1)))), 1),
                support=round(100*float(support[best])))
