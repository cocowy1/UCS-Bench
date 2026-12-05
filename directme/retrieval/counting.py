"""3D instance clustering, visual mark overlay, and temporal peak helpers for counting QA.

All functions are strictly causal (only using observations and frames <= t_q).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from directme.datasets.frame_paths import resolve_frame_path
from directme.retrieval.reliability import position_as_of


def classify_count_question(question: str) -> str:
    """Classify a counting question into one of four actionable subtypes."""
    ql = (question or "").lower().strip()
    if re.search(r"\bhow many times\b|\btimes did i\b|\bhow often\b", ql):
        return "times"
    if re.search(r"\bhow many\b|\bcount\b|几个|多少|数量", ql):
        if re.search(
            r"\b(now|currently|right now|at the moment|at this moment|"
            r"in front of me|on the|in the|inside the|left now|remaining)\b",
            ql,
        ):
            return "scoped_now"
        return "cumulative"
    return "other"


@dataclass
class InstanceCluster:
    """A deduplicated 3D physical object instance clustered across graph nodes."""

    cluster_id: int
    label: str
    p_world: np.ndarray
    node_ids: list[str] = field(default_factory=list)
    first_seen_s: float = 0.0
    last_seen_s: float = 0.0
    total_obs: int = 0
    max_reliability: float = 0.0
    relation: str = ""
    distance_m: float = 0.0
    rep_keyframe_path: str | None = None
    rep_bbox: list[float] | None = None
    # Map resolved frame path -> list of bboxes for this cluster on that frame
    frame_bboxes: dict[str, list[list[float]]] = field(default_factory=dict)


def _bbox_area(bbox: Any) -> float:
    if not bbox or len(bbox) != 4:
        return 0.0
    try:
        x1, y1, x2, y2 = [float(v) for v in bbox]
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)
    except Exception:
        return 0.0


def cluster_matched_nodes_3d(
    ctx,
    *,
    as_of_timestamp: float | None = None,
    strict_causal: bool = True,
    frames_root: str | None = None,
    radius_m: float = 1.2,
    covis_sep_m: float = 0.4,
    min_obs: int = 2,
    min_reliability: float = 0.40,
    max_clusters: int = 16,
) -> tuple[list[InstanceCluster], dict[str, list[tuple[int, str, list[float]]]]]:
    """Cluster positively-matched causal graph nodes into distinct 3D physical instances.

    Two nodes of the same label are merged if their 3D world positions (as of
    ``t_q``) are within ``radius_m`` AND they are NOT co-visible in the same
    frame at a separation > ``covis_sep_m`` (which guarantees two simultaneously
    visible instances such as two cups side by side are never collapsed).

    Returns:
        ``(clusters, frame_to_marks)`` where ``frame_to_marks[resolved_path]``
        is a list of ``(cluster_id, label, bbox_xyxy)`` tuples ready for visual
        overlay.
    """
    pos_items = [it for it in ctx.items if getattr(it, "match_type", "matched") != "fallback"]
    if not pos_items:
        return [], {}

    t_q = float(as_of_timestamp) if as_of_timestamp is not None else None

    # Gather causal observations and 3D positions per candidate item.
    candidates: list[dict[str, Any]] = []
    for it in pos_items:
        node = it.node
        causal_obs = [
            o for o in node.observations
            if t_q is None or (not strict_causal) or float(o.timestamp) <= t_q
        ]
        if not causal_obs:
            continue
        rel = float((it.reliability or {}).get("reliability") or 0.0)
        p = position_as_of(node, t_q) if (t_q is not None and strict_causal) else node.p_world
        p_arr = np.asarray(p, dtype=np.float64)
        if not np.all(np.isfinite(p_arr)):
            continue
        ts_set = {int(round(float(o.timestamp))) for o in causal_obs}
        candidates.append({
            "item": it,
            "node": node,
            "obs": causal_obs,
            "n_obs": len(causal_obs),
            "rel": rel,
            "p": p_arr,
            "ts_set": ts_set,
            "label": str(node.semantic_label or "object"),
        })

    if not candidates:
        return [], {}

    # Prefer multi-frame reliable tracks; relax if none pass.
    filtered = [c for c in candidates if c["n_obs"] >= min_obs and c["rel"] >= min_reliability]
    if not filtered:
        filtered = [c for c in candidates if c["rel"] >= 0.30] or candidates

    # Sort by persistence & reliability so cluster anchors are the cleanest tracks.
    filtered.sort(key=lambda c: (c["n_obs"] >= 2, c["rel"], c["n_obs"]), reverse=True)

    # Greedy 3D clustering with co-visibility guard.
    raw_clusters: list[dict[str, Any]] = []
    for cand in filtered:
        lbl_l = cand["label"].lower()
        p = cand["p"]
        # Use slightly tighter merge radius for small tabletop/handheld objects
        # and slightly looser for moving people across frames.
        rad = 1.5 if lbl_l == "person" else radius_m
        merged_into = None
        best_dist = float("inf")
        for cl in raw_clusters:
            if cl["label"].lower() != lbl_l:
                continue
            d = float(np.linalg.norm(p - cl["centroid"]))
            if d > rad:
                continue
            # Co-visibility guard: if both tracks appeared in the same second
            # and are > covis_sep_m apart, they are two distinct physical objects.
            if (cand["ts_set"] & cl["ts_set"]) and d > covis_sep_m:
                continue
            if d < best_dist:
                best_dist = d
                merged_into = cl
        if merged_into is not None:
            merged_into["members"].append(cand)
            merged_into["ts_set"] |= cand["ts_set"]
            # Weighted centroid update
            ws = [max(1, m["n_obs"]) for m in merged_into["members"]]
            merged_into["centroid"] = sum(m["p"] * w for m, w in zip(merged_into["members"], ws)) / float(sum(ws))
        else:
            raw_clusters.append({
                "label": cand["label"],
                "centroid": p.copy(),
                "ts_set": set(cand["ts_set"]),
                "members": [cand],
            })

    # Order clusters chronologically by first appearance so #1, #2, #3... match video order!
    def _cl_first_ts(cl: dict[str, Any]) -> float:
        return min(float(o.timestamp) for m in cl["members"] for o in m["obs"])

    raw_clusters.sort(key=_cl_first_ts)
    raw_clusters = raw_clusters[:max_clusters]

    clusters: list[InstanceCluster] = []
    frame_to_marks: dict[str, list[tuple[int, str, list[float]]]] = {}

    for cid, cl in enumerate(raw_clusters, 1):
        all_obs = [o for m in cl["members"] for o in m["obs"]]
        all_ts = [float(o.timestamp) for o in all_obs]
        best_member = max(cl["members"], key=lambda m: (m["rel"], m["n_obs"]))
        ego = best_member["item"].egocentric

        # Pick best representative observation with an existing keyframe + bbox
        best_obs_score = -1.0
        rep_path: str | None = None
        rep_bbox: list[float] | None = None
        frame_bboxes: dict[str, list[list[float]]] = {}

        for o in all_obs:
            resolved = resolve_frame_path(getattr(o, "keyframe_path", None), frames_root=frames_root)
            if not resolved:
                continue
            bbox = getattr(o, "bbox", None)
            if bbox and len(bbox) == 4:
                b_list = [float(v) for v in bbox]
                frame_bboxes.setdefault(resolved, []).append(b_list)
                score = float(getattr(o, "det_conf", 0.5) or 0.5) * math.sqrt(max(1.0, _bbox_area(b_list)))
                if score > best_obs_score:
                    best_obs_score = score
                    rep_path = resolved
                    rep_bbox = b_list
            elif rep_path is None:
                rep_path = resolved

        # Register at most one crisp box per (frame, cluster_id) to avoid clutter
        for fpath, blist in frame_bboxes.items():
            best_b = max(blist, key=_bbox_area)
            frame_to_marks.setdefault(fpath, []).append((cid, cl["label"], best_b))

        clusters.append(
            InstanceCluster(
                cluster_id=cid,
                label=cl["label"],
                p_world=cl["centroid"],
                node_ids=[m["node"].node_id for m in cl["members"]],
                first_seen_s=round(min(all_ts), 1),
                last_seen_s=round(max(all_ts), 1),
                total_obs=len(all_obs),
                max_reliability=round(max(m["rel"] for m in cl["members"]), 2),
                relation=str(ego.get("relation", "")),
                distance_m=round(float(ego.get("distance_m", 0.0)), 2),
                rep_keyframe_path=rep_path,
                rep_bbox=rep_bbox,
                frame_bboxes=frame_bboxes,
            )
        )

    return clusters, frame_to_marks


_MARK_PALETTE = [
    (255, 220, 0),   # bright yellow
    (0, 230, 255),   # cyan
    (255, 90, 90),   # coral red
    (90, 255, 110),  # bright green
    (255, 150, 0),   # orange
    (220, 120, 255), # violet
]


def annotate_image_with_cluster_boxes(
    img: Image.Image,
    marks: list[tuple[int, str, list[float]]],
    max_boxes: int = 8,
) -> Image.Image:
    """Draw clean numbered bounding boxes (#1, #2, ...) onto a copy of ``img``."""
    if not marks:
        return img
    out = img.copy().convert("RGB")
    w, h = out.size
    draw = ImageDraw.Draw(out)
    line_w = max(2, int(round(min(w, h) / 220.0)))
    font_px = max(14, int(round(min(w, h) / 28.0)))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_px)
    except Exception:
        font = ImageFont.load_default()

    for cid, _label, bbox in marks[:max_boxes]:
        x1, y1, x2, y2 = [float(v) for v in bbox]
        x1 = max(0.0, min(float(w - 1), x1))
        y1 = max(0.0, min(float(h - 1), y1))
        x2 = max(0.0, min(float(w - 1), x2))
        y2 = max(0.0, min(float(h - 1), y2))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        color = _MARK_PALETTE[(cid - 1) % len(_MARK_PALETTE)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
        tag = f"#{cid}"
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = max(2, line_w)
        ty = max(0.0, y1 - th - 2 * pad)
        tx = min(max(0.0, x1), max(0.0, w - tw - 2 * pad))
        draw.rectangle([tx, ty, tx + tw + 2 * pad, ty + th + 2 * pad], fill=color)
        draw.text((tx + pad, ty + pad), tag, fill=(0, 0, 0), font=font)
    return out


def select_temporal_peak_indices(
    scores: list[float],
    *,
    n_peaks: int = 8,
    min_gap: int = 3,
    window: int = 1,
) -> list[int]:
    """Select distinct local-maximum peak indices separated by at least ``min_gap``."""
    n = len(scores)
    if n == 0 or n_peaks <= 0:
        return []
    # Identify local maxima (or plateau starts)
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    peaks: list[int] = []
    for idx in order:
        if any(abs(idx - p) < min_gap for p in peaks):
            continue
        peaks.append(idx)
        if len(peaks) >= n_peaks:
            break
    chosen: set[int] = set()
    for p in peaks:
        for off in range(-window, window + 1):
            j = p + off
            if 0 <= j < n:
                chosen.add(j)
    return sorted(chosen)
