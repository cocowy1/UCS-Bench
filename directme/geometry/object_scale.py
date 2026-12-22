"""Absolute scale of a reconstruction from the size of common objects.

Depth + pose backends differ in what one unit of their world frame is worth:
Depth Anything 3 comes out close to a metre, SCAL3R's unit is arbitrary and
changes from video to video (its first block sets it, its later blocks drift).
Downstream everything assumes metres (reachability radii, jump thresholds, the
size an object should have), so a backend like SCAL3R has to be scaled first.

The scale is read off objects whose height is known and roughly view
invariant (a person, a refrigerator): an object ``H`` tall at depth ``z``
covers ``f * H / z`` pixels, so from the pixels it does cover follows how tall
it is in the reconstruction's units, and from how tall it should be, how many
units a metre is. Boxes are truncated by occlusion and framing, so the estimate
is biased towards fewer units per metre (an object looks smaller than it is,
so a metre is taken to be fewer units, one unit to be worth more metres); the
bias is the same for every backend, and it is small next to the factor of five
or more between a backend's videos that this corrects.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from directme.geometry.poses import SE3

# Height (m) of classes whose bounding-box height is roughly view invariant,
# under the detector's class names (directme/perception/adapters/Object.yaml).
# Left out on purpose: Monitor/TV (a 0.3 m monitor and a 0.9 m television share
# the class), Cell Phone and Sink (whatever orientation they are seen in),
# Cabinet/shelf and Bed (0.4 m to 2 m, or a depth seen from above).
CANONICAL_HEIGHT_M = {
    "Person": 1.70, "Refrigerator": 1.75, "Couch": 0.85, "Chair": 0.90, "Toilet": 0.75,
    "Oven": 0.60, "Microwave": 0.30, "Bottle": 0.25, "Cup": 0.10, "Air Conditioner": 0.30,
    "Power outlet": 0.10,
}
MIN_OBS_PER_CLASS = 5
# A unit per metre outside this range is a broken estimate (a wrong class, a wrong depth), not a scale.
PLAUSIBLE_UNIT = (0.002, 50.0)
# A segment whose unit lies farther than this from the median segment is not believed (see scale_per_segment).
SEGMENT_OUTLIER = 15.0


def units_per_metre(depth: float, box_height_px: float, focal_y_px: float, label: str) -> float | None:
    """Units per metre seen through one detected object; ``None`` if it is of no known height."""
    canonical = CANONICAL_HEIGHT_M.get(str(label))
    if not canonical or not (depth > 0 and box_height_px > 0 and focal_y_px > 0):
        return None
    return float(depth * box_height_px / focal_y_px / canonical)


def scale_from_objects(
    per_class: dict[str, list[float]], min_obs: int = MIN_OBS_PER_CLASS, plausible: tuple[float, float] | None = PLAUSIBLE_UNIT,
) -> dict:
    """``{"units_per_metre": u or None, "classes": {label: {"n": n, "units_per_metre": median}}}``.

    ``per_class`` maps a label to the units-per-metre read off each of its
    detections. The scale is the median over the classes with at least
    ``min_obs`` detections, so that one numerous class does not decide it on
    its own; ``None`` when no class qualifies or the result is implausible.
    """
    classes = {}
    for label, values in per_class.items():
        if len(values) >= min_obs:
            classes[label] = {"n": len(values), "units_per_metre": float(np.median(values))}
    unit = float(np.median([c["units_per_metre"] for c in classes.values()])) if classes else None
    if unit is not None and plausible and not (plausible[0] <= unit <= plausible[1]):
        unit = None
    return {"units_per_metre": unit, "classes": classes}


def scale_poses(poses: Sequence[SE3], k: float) -> list[SE3]:
    """The same camera orientations, ``k`` times as far apart (``k`` = metres per unit)."""
    return [SE3.from_rotation_translation(p.rotation, np.asarray(p.translation, dtype=float) * k) for p in poses]


def scale_per_segment(
    per_segment: list[dict[str, list[float]]], reference: Sequence[float | None] | None = None, min_obs: int = 3,
) -> list[float | None]:
    """Units per metre of every segment of a reconstruction; ``None`` only where nothing is known.

    The unit of a SCAL3R reconstruction changes wherever the scale that its
    block alignment accumulated changes: by 1.3x to 2.7x from one block to the
    next, 50x over a 1200-frame video. One number cannot scale such a video, so
    ``per_segment[b]`` (the units-per-metre read off the objects seen in segment
    ``b``, as ``classes`` for :func:`scale_from_objects`) gives segment ``b`` its
    own scale: the median over the classes seen in it at least ``min_obs``
    times, each class moved onto the class seen most in the video by the one
    factor the blocks where both appear agree on (a video of low chairs beside
    standing people would otherwise alternate between two scales wherever the
    people leave the frame). A segment more than ``SEGMENT_OUTLIER`` from the
    median segment is taken for a wrong reading. A segment without a reading of
    its own takes the unit of the nearest segment that has one, times the ratio
    of ``reference[b]`` (a length in reconstruction units that should not change
    from segment to segment, such as the depth of the floor at the bottom of the
    frames; unknown where falsy), because the unit jumps exactly at the segment
    boundaries.
    """
    seen = [scale_from_objects(classes, min_obs=min_obs, plausible=None)["classes"] for classes in per_segment]
    counted = Counter({label: sum(seg[label]["n"] for seg in seen if label in seg) for seg in seen for label in seg})
    lead = max(counted, key=counted.get) if counted else None
    offset = {}
    for label in counted:
        together = [np.log(seg[lead]["units_per_metre"] / seg[label]["units_per_metre"]) for seg in seen if label in seg and lead in seg]
        offset[label] = float(np.median(together)) if together else 0.0
    units = [float(np.median([c["units_per_metre"] * np.exp(offset[label]) for label, c in seg.items()])) if seg else None for seg in seen]
    read = [u for u in units if u is not None]
    if not read:
        return units
    middle = float(np.median(read))
    for b, u in enumerate(units):
        if u is not None and not (middle / SEGMENT_OUTLIER <= u <= middle * SEGMENT_OUTLIER):
            units[b] = None
    known = [b for b, u in enumerate(units) if u is not None]
    for b in range(len(units)):
        if units[b] is not None:
            continue
        nearest = min(known, key=lambda k: (abs(k - b), k > b))
        ratio = 1.0
        if reference is not None and reference[b] and reference[nearest]:
            ratio = reference[b] / reference[nearest]
        units[b] = units[nearest] * ratio
    return units


def scale_segments(poses: Sequence[SE3], units: Sequence[float], segment_of: Sequence[int]) -> list[SE3]:
    """The same orientations, each segment's motion in metres, the segments joined end to end.

    ``units[b]`` is the units per metre of segment ``b`` and ``segment_of[f]``
    the segment of frame ``f``. Inside a segment the camera moves ``units[b]``
    units per metre, so its steps are divided by it. The step from one segment
    to the next is not a distance at all (its ends are in two different units),
    so it is replaced by the mean of the last step inside the segment before and
    the first step inside the segment after.
    """
    centres = np.asarray([p.translation for p in poses], dtype=float)
    out = np.zeros_like(centres)
    for f in range(1, len(centres)):
        b = segment_of[f]
        if segment_of[f - 1] == b:
            step = (centres[f] - centres[f - 1]) / units[b]
        else:
            before = f >= 2 and segment_of[f - 2] == segment_of[f - 1]
            after = f + 1 < len(centres) and segment_of[f + 1] == b
            parts = []
            if before:
                parts.append((centres[f - 1] - centres[f - 2]) / units[segment_of[f - 1]])
            if after:
                parts.append((centres[f + 1] - centres[f]) / units[b])
            step = np.mean(parts, axis=0) if parts else np.zeros(3)
        out[f] = out[f - 1] + step
    return [SE3.from_rotation_translation(p.rotation, out[i]) for i, p in enumerate(poses)]
