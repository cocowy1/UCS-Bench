"""Place a chunk of depth + pose estimates in the frame and the unit of the stream before it.

A depth + pose backend such as DA3 reconstructs every chunk on its own: the
chunk's first frame is the reference and one unit of its depth is worth an
arbitrary number of world units (in 60-frame chunks of museum_part001 the unit
of a chunk was 0.54 to 1.41 times that of the chunk before; in 300-frame
chunks, 0.85 to 1.37). Pinning the first camera pose of a chunk on the last one
of the chunk before, as
:func:`directme.geometry.poses.propagate_chunk_local_poses` does, leaves three
errors at every boundary: the camera motion between those two frames is
dropped, the new chunk keeps its own unit, and the whole chunk is turned by
whatever error that one pose carries. Everything seen after a boundary then
sits metres from where the chunk before put it, and the floor of every chunk
lies at its own height and tilt.

The frames a chunk shares with the one before give all three. The unit is the
ratio of a shared frame's two depth maps: a robust estimate of relative scale,
subject to depth errors and drift within either chunk. (The four shared frames of a boundary of the museum
video agreed to within 0.4 to 18 percent, usually 5; the median depths of the
last frame before and the first frame after a boundary, two different images,
disagreed by up to 34 times.) The pose is taken from the last shared frame,
exactly: a chunk is least accurate far from its reference frame, so its tail
is the worst part to lean on and the head of the new chunk, near its reference frame, the best. Pinned there the new chunk continues from the
previous chunk's last frame with the motion between the two as the new chunk
measured it. A least-squares fit over several shared frames was worse: it
pulled the new chunk onto the drifted tail of the previous one and left a seam
(on the museum video the depth of 0.84 of the pixels of consecutive frames
across a boundary agreed, against 0.89 pinned on the last shared frame and
0.91 inside chunks; the old chaining: 0.21).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from directme.geometry.poses import SE3

# Fewer pixels than this in a depth map leave nothing for a ratio to say.
MIN_SCALE_PIXELS = 100
# A ratio outside this range is a broken depth map, not a unit.
PLAUSIBLE_SCALE = (0.1, 10.0)


@dataclass
class SharedFrame:
    """One frame as each of two consecutive chunks estimated it.

    ``world_pose`` / ``world_depth`` are the first chunk's, already in the
    frame and the unit of the stream; ``local_pose`` / ``local_depth`` are the
    second chunk's, in its own frame and unit.
    """

    world_pose: SE3
    local_pose: SE3
    world_depth: np.ndarray | None = None
    local_depth: np.ndarray | None = None
    previous_focal: tuple[float, float] | None = None
    current_focal: tuple[float, float] | None = None
    metric_scale: float | None = None


@dataclass
class ChunkAlignment:
    """Where a chunk's own frame and unit sit in the stream's.

    A chunk-local point ``x`` is at ``scale * rotation @ x + translation`` in
    the stream, so a camera ``scale`` times as far from the origin sees points
    ``scale`` times as deep.
    """

    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    def apply(self, pose: SE3) -> SE3:
        """A chunk-local camera pose as a stream pose."""
        return SE3.from_rotation_translation(
            self.rotation @ pose.rotation,
            self.scale * (self.rotation @ pose.translation) + self.translation,
        )


def depth_unit_ratio(previous: np.ndarray, current: np.ndarray) -> float | None:
    """Units of ``previous`` per unit of ``current``, from the two depth maps of one frame.

    ``None`` when the maps do not share a pixel grid or have too few pixels
    with a depth in both.
    """
    previous = np.asarray(previous, dtype=float)
    current = np.asarray(current, dtype=float)
    if previous.shape != current.shape or previous.ndim != 2:
        return None
    both = np.isfinite(previous) & np.isfinite(current) & (previous > 0) & (current > 0)
    if int(both.sum()) < MIN_SCALE_PIXELS:
        return None
    return float(np.median(previous[both] / current[both]))


# Symmetric multiplicative tolerances for the metric DA3 backend only.
MAX_FOCAL_FACTOR = 1.15
MAX_METRIC_FACTOR = 1.25


def _da3_checks(shared, scale):
    factors = []
    for frame in shared:
        if frame.previous_focal is None or frame.current_focal is None:
            continue
        a, b = np.asarray(frame.previous_focal), np.asarray(frame.current_focal)
        if np.all(np.isfinite([a, b])) and np.all(a > 0) and np.all(b > 0):
            factors.append(float(np.maximum(a / b, b / a).max()))
    focal = float(np.median(factors)) if factors else None
    # All frames of this inference carry the same chunk-wide metric estimate.
    hint = shared[-1].metric_scale
    if hint is not None and not (np.isfinite(hint) and hint > 0):
        hint = None
    reasons = []
    if focal is not None and focal > MAX_FOCAL_FACTOR:
        reasons.append("focal")
    if hint is not None and max(scale / hint, hint / scale) > MAX_METRIC_FACTOR:
        reasons.append("metric")
    return {"focal_factor": focal, "metric_scale": hint, "reasons": reasons}


def align_chunk(shared: Sequence[SharedFrame]) -> tuple[ChunkAlignment, dict]:
    """The :class:`ChunkAlignment` of a chunk on the frames it shares with the stream.

    ``shared`` lists those frames in time order, the last one being the last
    frame of the chunk before. The second value describes the estimate:
    ``scale`` (world units per chunk unit, 1.0 when no shared frame had two
    depth maps or scale validation failed), ``scale_estimated``,
    ``scale_readings`` (one per shared frame that had two depth maps) and
    ``overlap_drift_m`` (how far, once the chunk is placed, the other shared
    frames land from where the chunk before put them: the two chunks'
    disagreement about the camera motion inside the overlap, which is the
    drift of the previous chunk's tail).
    """
    if not shared:
        raise ValueError("align_chunk needs at least one shared frame")
    readings = [
        ratio
        for ratio in (depth_unit_ratio(frame.world_depth, frame.local_depth) for frame in shared)
        if ratio is not None
    ]
    scale = float(np.median(readings)) if readings else 1.0
    estimated = bool(readings)
    if not PLAUSIBLE_SCALE[0] <= scale <= PLAUSIBLE_SCALE[1]:
        scale, estimated = 1.0, False

    checks = _da3_checks(shared, scale)
    if estimated and "focal" in checks["reasons"]:
        # Preserve DA3's native metric depth and translation together.
        scale, estimated = 1.0, False
    elif estimated and "metric" in checks["reasons"]:
        # Only reduce a proposed correction. A noisy hint must never reverse
        # it or create a scale change when the overlap already agrees.
        hint = checks["metric_scale"]
        lo, hi = min(1.0, hint / MAX_METRIC_FACTOR), max(1.0, hint * MAX_METRIC_FACTOR)
        scale = float(np.clip(scale, lo, hi))

    pin = shared[-1]
    rotation = np.asarray(pin.world_pose.rotation, dtype=float) @ np.asarray(pin.local_pose.rotation, dtype=float).T

    def place(unit: float) -> tuple[ChunkAlignment, float | None]:
        transform = ChunkAlignment(
            scale=unit,
            rotation=rotation,
            translation=pin.world_pose.translation - unit * (rotation @ pin.local_pose.translation),
        )
        errors = [
            np.linalg.norm(transform.apply(frame.local_pose).translation - frame.world_pose.translation)
            for frame in shared[:-1]
        ]
        return transform, float(np.median(errors)) if errors else None

    alignment, drift = place(scale)
    # A depth match at the very end of a drifting trajectory can be local
    # to that seam. Do not propagate it over a whole metric DA3 chunk if
    # the typical pose error exceeds the entire observed motion from the pin.
    # Require two other poses and ignore sub-decimetre tracking noise.
    rejected = False
    if estimated and len(shared) >= 3 and drift is not None:
        radius = max(np.linalg.norm(f.world_pose.translation - pin.world_pose.translation) for f in shared[:-1])
        if drift > max(0.1, radius):
            scale, estimated, rejected = 1.0, False, True
            alignment, drift = place(scale)
    return alignment, {
        "scale": scale,
        "scale_estimated": estimated,
        "scale_readings": readings,
        "overlap_drift_m": drift,
        "scale_rejected_by_motion": rejected,
        "da3_checks": checks,
    }
