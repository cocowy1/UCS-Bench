"""Interactive HTML inspector for a DirectMe scene graph.

The report is a single self-contained HTML file — graph data, keyframe
thumbnails, JS and CSS are all inlined — so it can be copied off the server
and opened in any browser without running a web server.  A static PNG
overview is written next to it for slides / chat thumbnails.

Panels
------
Map     top-down XZ canvas: ego trajectory, camera FOV wedge, object nodes,
        raw observations, ``near`` edges and place hulls.  Pan / zoom, time
        scrubbing, colour by label / first-seen time / height / #observations.
Node    (right-hand panel) per-node keyframe crops with detection boxes and
        the observation table.
Labels  thumbnail gallery grouped by semantic label.
Frames  filmstrip of the keyframes with every stored detection drawn.
Check   automatic sanity checks: intrinsics / pixel-coordinate consistency,
        fragmentation, observation spread, trajectory jumps, place labels...

Heavy dependencies are imported lazily: Pillow only when thumbnails are
embedded, matplotlib only for the PNG overview.
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from directme.datasets.frame_paths import resolve_frame_path
from directme.mapping.scene_graph import label_merge_threshold

# Saturated, print-safe categorical palette; labels beyond the palette are gray.
_CATEGORY_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    "#e377c2", "#17becf", "#bcbd22", "#7f7f7f", "#e6194b", "#4363d8",
    "#f58231", "#911eb4", "#469990", "#9a6324", "#800000", "#000075",
]
_OTHER_COLOR = "#b8b8b8"

# Place labels that plausibly name a room / scene rather than an object.
_ROOM_WORDS = {
    "kitchen", "living_room", "living room", "bedroom", "bathroom", "office",
    "hallway", "corridor", "stairs", "staircase", "garage", "balcony", "garden",
    "yard", "dining_room", "dining room", "laundry_room", "laundry room",
    "closet", "store", "shop", "restaurant", "cafe", "street", "outdoor",
    "indoor", "indoors", "classroom", "library", "gym", "basement", "attic",
    "lobby", "conference_room", "conference room", "meeting_room",
    "meeting room", "toilet", "restroom", "place", "unknown",
}
_NUM_RE = re.compile(r"\d+")

# Column layout of the compact per-observation rows embedded in the report:
# [t, frame, p_world(3), p_cam(3), conf, pose_conf, bbox(4), frame_idx, crop]
_OBS_BBOX = slice(10, 14)
_OBS_CROP = 15


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _r(value: Any, nd: int = 3) -> float | None:
    """Round to ``nd`` decimals; non-finite values become ``None`` (strict JSON)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _r3(seq: Any) -> list[float | None]:
    return [_r(v) for v in list(seq)[:3]]


def _finite_seq(seq: Any, n: int) -> bool:
    try:
        vals = [float(v) for v in list(seq)[:n]]
    except (TypeError, ValueError):
        return False
    return len(vals) == n and all(math.isfinite(v) for v in vals)


def _node_first_seen(node: dict[str, Any]) -> float | None:
    for key in ("first_seen_timestamp", "created_at"):
        if node.get(key) is not None:
            return float(node[key])
    ts = [o.get("timestamp") for o in node.get("observations", []) if o.get("timestamp") is not None]
    return float(min(ts)) if ts else None


def _fit_line(u: np.ndarray, r: np.ndarray) -> tuple[float, float, float]:
    """Least-squares ``r ≈ a·u + b``; returns ``(a, b, R²)``."""
    A = np.stack([u, np.ones_like(u)], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, r, rcond=None)
    pred = A @ np.array([a, b])
    ss_res = float(np.sum((r - pred) ** 2))
    ss_tot = float(np.sum((r - r.mean()) ** 2))
    return float(a), float(b), 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def _safe_div(a: float, b: float) -> float:
    try:
        v = a / b
    except ZeroDivisionError:
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def _pct(part: float, whole: float) -> str:
    return f"{100.0 * part / whole:.0f}%" if whole else "–"


def _probe_image_size(paths: list[str], frames_root: str | Path | None) -> tuple[int, int] | None:
    """Read the pixel size of the first resolvable keyframe (header only)."""
    try:
        from PIL import Image
    except ImportError:
        return None
    for p in paths[:8]:
        f = resolve_frame_path(p, frames_root=frames_root)
        if not f:
            continue
        try:
            with Image.open(f) as im:
                return int(im.size[0]), int(im.size[1])
        except Exception:
            continue
    return None


class _FrameRegistry:
    """Deduplicates keyframe paths and resolves them against ``frames_root``."""

    def __init__(self, frames_root: str | Path | None):
        self.frames_root = frames_root
        self.by_path: dict[str, int] = {}
        self.frames: list[dict[str, Any]] = []

    def add(
        self,
        path: str | None,
        *,
        frame_index: int | None = None,
        timestamp: float | None = None,
    ) -> int:
        if not path:
            return -1
        key = str(path)
        idx = self.by_path.get(key)
        if idx is None:
            idx = len(self.frames)
            self.by_path[key] = idx
            self.frames.append({
                "path": key,
                "file": resolve_frame_path(key, frames_root=self.frames_root),
                "fi": -1, "t": None, "ch": None, "scene": None, "n": 0,
                "ctx": None, "thumb": None, "dets": [],
            })
        f = self.frames[idx]
        if f["fi"] < 0:
            nums = _NUM_RE.findall(Path(key).stem)
            f["fi"] = int(frame_index) if frame_index is not None else (int(nums[-1]) if nums else 0)
        if f["t"] is None and timestamp is not None:
            f["t"] = _r(timestamp, 3)
        return idx


# ---------------------------------------------------------------------------
# Image-free analysis
# ---------------------------------------------------------------------------
@dataclass
class GraphSummary:
    """Compact, JSON-ready view of a scene graph plus arrays for the checks."""

    meta: dict[str, Any]
    nodes: list[dict[str, Any]]
    tl: dict[str, list]
    places: list[dict[str, Any]]
    frames: list[dict[str, Any]]
    edges: list[list[Any]]
    labels: list[dict[str, Any]]
    checks: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    # numpy arrays (not embedded in the HTML)
    anchor: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    obs_count: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    spread: np.ndarray = field(default_factory=lambda: np.zeros(0))
    obs_pcam: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    obs_uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    obs_valid: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    obs_ref: list[tuple[int, int]] = field(default_factory=list)
    obs_bbox: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    # chunk id of each observation's frame (graphs store intrinsics per chunk)
    obs_chunk: list[Any] = field(default_factory=list)


def summarize_graph(
    graph: dict[str, Any],
    *,
    scene_id: str | None = None,
    graph_path: str | Path | None = None,
    frames_root: str | Path | None = None,
) -> GraphSummary:
    """Extract the compact view of ``graph`` (no pixels are read).

    ``scene_id`` defaults to the directory name of ``graph_path``.  Keyframes
    are resolved against ``frames_root`` but not decoded, so this stage is
    cheap enough to run over hundreds of graphs.
    """
    nodes_raw = list(graph.get("nodes", []))
    reg = _FrameRegistry(frames_root)
    if scene_id is None and graph_path is not None:
        # <root>/<uid>/directme_mapping_run/scene_graph.json -> uid, not "directme_mapping_run"
        scene_id = Path(graph_path).parent.name
        if scene_id == "directme_mapping_run":
            scene_id = Path(graph_path).parent.parent.name

    # --- ego timeline -------------------------------------------------------
    tl: dict[str, list] = {"t": [], "fi": [], "ch": [], "p": [], "f": [], "scene": []}
    for rec in (graph.get("metadata") or {}).get("ego_pose_timeline", []) or []:
        tr = rec.get("translation")
        if not tr or len(tr) < 3:
            continue
        T = rec.get("T_world_from_camera")
        fwd = [T[0][2], T[1][2], T[2][2]] if T and len(T) == 4 else [0.0, 0.0, 1.0]
        tl["t"].append(_r(rec.get("timestamp") or 0.0, 3))
        tl["fi"].append(int(rec.get("frame_index", len(tl["t"]))))
        tl["ch"].append(rec.get("chunk_id"))
        tl["p"].append(_r3(tr))
        tl["f"].append(_r3(fwd))
        tl["scene"].append(rec.get("scene_tag"))
    chunk_of_frame = {fi: ch for fi, ch in zip(tl["fi"], tl["ch"]) if ch is not None}

    # --- image size in detection pixels (needed before normalising dets) ----
    kf_paths = [str(o.get("keyframe_path")) for n in nodes_raw for o in n.get("observations", []) if o.get("keyframe_path")]
    kf_paths += [str(k) for n in nodes_raw for k in n.get("keyframes", []) or [] if k]
    size = _probe_image_size(kf_paths, frames_root) if kf_paths else None
    if size is None:
        xs = [float(o["bbox_xyxy"][2]) for n in nodes_raw for o in n.get("observations", []) if _finite_seq(o.get("bbox_xyxy"), 4)]
        ys = [float(o["bbox_xyxy"][3]) for n in nodes_raw for o in n.get("observations", []) if _finite_seq(o.get("bbox_xyxy"), 4)]
        size = (int(math.ceil(max(xs) / 2.0)) * 2 if xs else 1920, int(math.ceil(max(ys) / 2.0)) * 2 if ys else 1080)
    img_w, img_h = float(size[0]), float(size[1])

    # --- label colours -------------------------------------------------------
    counts = Counter(str(n.get("semantic_label", "?")) for n in nodes_raw)
    ordered = [l for l, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    colors = {l: (_CATEGORY_PALETTE[i] if i < len(_CATEGORY_PALETTE) else _OTHER_COLOR) for i, l in enumerate(ordered)}

    # --- nodes ---------------------------------------------------------------
    nodes: list[dict[str, Any]] = []
    anchors: list[list[float]] = []
    obs_counts: list[int] = []
    spreads: list[float] = []
    pcam_rows: list[list[float]] = []
    uv_rows: list[list[float]] = []
    bbox_rows: list[list[float]] = []
    obs_chunk: list[Any] = []
    valid_flags: list[bool] = []
    obs_ref: list[tuple[int, int]] = []
    for i, raw in enumerate(nodes_raw):
        label = str(raw.get("semantic_label", "?"))
        obs = raw.get("observations", []) or []
        spa = raw.get("spatial_absolute") or {}
        anchor = spa.get("p_world") or (obs[-1].get("p_world") if obs else None) or [0.0, 0.0, 0.0]
        anchor = [float(v) for v in list(anchor)[:3]]
        first = _node_first_seen(raw)
        ts = [float(o["timestamp"]) for o in obs if o.get("timestamp") is not None]
        last = raw.get("updated_at")
        last = float(last) if last is not None else (max(ts) if ts else first)
        first = last if first is None else first
        last = first if last is None else last

        rows: list[list[Any]] = []
        max_spread = 0.0
        dys: list[float] = []
        for j, o in enumerate(obs):
            pc, bb = o.get("p_cam"), o.get("bbox_xyxy")
            has_pc = _finite_seq(pc, 3)
            has_bb = _finite_seq(bb, 4)
            pw = o.get("p_world") or anchor
            if _finite_seq(pw, 3):
                max_spread = max(max_spread, math.dist([float(v) for v in list(pw)[:3]], anchor))
            t = _r(o.get("timestamp"), 3)
            fi = o.get("frame_index")
            frame_idx = -1
            if o.get("keyframe_path"):
                frame_idx = reg.add(str(o["keyframe_path"]), frame_index=int(fi) if fi is not None else None, timestamp=t)
                if frame_idx >= 0:
                    f = reg.frames[frame_idx]
                    f["n"] += 1
                    f["ch"] = chunk_of_frame.get(int(fi)) if fi is not None else None
                    f["scene"] = next((tl["scene"][k] for k, x in enumerate(tl["fi"]) if x == fi), None)
            rows.append([
                t, fi, *_r3(pw), *(_r3(pc) if has_pc else [None, None, None]),
                _r(o.get("confidence"), 3), _r(o.get("pose_confidence"), 3),
                *([float(v) for v in bb] if has_bb else [None] * 4), frame_idx, None,
            ])
            if has_pc:
                dys.append(float(pc[1]))
            pcam_rows.append([float(v) for v in pc] if has_pc else [np.nan] * 3)
            uv_rows.append([(bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0] if has_bb else [np.nan, np.nan])
            bbox_rows.append([float(v) for v in bb] if has_bb else [np.nan] * 4)
            obs_chunk.append(chunk_of_frame.get(int(fi)) if fi is not None and chunk_of_frame.get(int(fi)) is not None else None)
            valid_flags.append(has_pc and has_bb)
            obs_ref.append((i, j))
            if frame_idx >= 0 and has_bb:
                reg.frames[frame_idx]["dets"].append([i, j, bb[0] / img_w, bb[1] / img_h, bb[2] / img_w, bb[3] / img_h])

        kfs = [reg.add(str(k)) for k in raw.get("keyframes", []) or [] if k]
        attrs = {k: v for k, v in (raw.get("attributes") or {}).items() if k not in ("color_hsv_histogram", "semantic_embedding")}
        nodes.append({
            "id": str(raw.get("node_id", f"node_{i}")),
            "label": label,
            "color": colors[label],
            "place": raw.get("place_id"),
            "first": _r(first), "last": _r(last),
            "n": len(obs),
            "p": _r3(anchor),
            "spread": _r(max_spread),
            "dy": _r(float(np.median(dys))) if dys else None,
            "tracks": [str(t_) for t_ in raw.get("track_ids", []) or []],
            "attrs": attrs,
            "kfs": kfs,
            "obs": rows,
            "raw": {k: v for k, v in raw.items() if k not in ("observations", "attributes", "spatial_absolute")},
        })
        anchors.append(anchor)
        obs_counts.append(len(obs))
        spreads.append(max_spread)

    # Sort keyframes by frame index and remap the indices stored in the nodes.
    order = sorted(range(len(reg.frames)), key=lambda k: (reg.frames[k]["fi"], k))
    remap = {old: new for new, old in enumerate(order)}
    frames = [reg.frames[k] for k in order]
    for n in nodes:
        n["kfs"] = [remap[k] for k in n["kfs"]]
        for row in n["obs"]:
            if row[14] >= 0:
                row[14] = remap[row[14]]

    # --- places / edges ------------------------------------------------------
    id_to_idx = {n["id"]: i for i, n in enumerate(nodes)}
    places = []
    for pid, p in (graph.get("place_nodes") or {}).items():
        members = [id_to_idx[m] for m in p.get("member_node_ids", []) if m in id_to_idx]
        c = p.get("centroid") or [0.0, 0.0, 0.0]
        places.append({"id": str(p.get("place_id", pid)), "label": str(p.get("label", "")), "c": _r3(c), "m": members})
    edges = []
    n_in_place = 0
    for e in graph.get("edges", []) or []:
        rel = e.get("relation")
        if rel == "near":
            a, b = id_to_idx.get(str(e.get("source"))), id_to_idx.get(str(e.get("target")))
            if a is not None and b is not None:
                edges.append([a, b, _r(e.get("distance_m"), 2)])
        elif rel == "in_place":
            n_in_place += 1

    # --- per-label rollup -----------------------------------------------------
    members = defaultdict(list)
    obs_per = Counter()
    single_per = Counter()
    for i, n in enumerate(nodes):
        members[n["label"]].append(i)
        obs_per[n["label"]] += n["n"]
        single_per[n["label"]] += 1 if n["n"] == 1 else 0
    labels = [
        {"label": l, "color": colors[l], "nodes": counts[l], "obs": obs_per[l], "singletons": single_per[l], "idx": members[l]}
        for l in ordered
    ]

    # --- meta -----------------------------------------------------------------
    P = np.asarray(tl["p"], dtype=float) if tl["p"] else np.zeros((0, 3))
    steps = np.linalg.norm(np.diff(P, axis=0), axis=1) if len(P) > 1 else np.zeros(0)
    t_max = max([tl["t"][-1] if tl["t"] else 0.0] + [n["last"] or 0.0 for n in nodes] + [0.0])
    drift = (graph.get("metadata") or {}).get("drift_telemetry", {}) or {}
    n_single = sum(1 for c in obs_counts if c == 1)
    meta = {
        "scene_id": scene_id or "",
        "graph_path": str(graph_path) if graph_path is not None else None,
        "schema_version": graph.get("schema_version"),
        "reference_frame": graph.get("reference_frame"),
        "n_nodes": len(nodes),
        "n_obs": int(sum(obs_counts)),
        "n_edges_near": len(edges),
        "n_in_place": n_in_place,
        "n_places": len(places),
        "n_labels": len(labels),
        "n_frames": len(frames),
        "n_frames_missing": sum(1 for f in frames if not f["file"]),
        "n_timeline": len(tl["t"]),
        "t_max": _r(t_max),
        "duration_s": _r(tl["t"][-1] - tl["t"][0]) if tl["t"] else 0.0,
        "path_m": _r(float(steps.sum())),
        "max_step_m": _r(float(steps.max())) if steps.size else 0.0,
        "chunks": sorted({c for c in tl["ch"] if c is not None}),
        "image_w": img_w,
        "image_h": img_h,
        "max_obs_per_node": max(obs_counts) if obs_counts else 0,
        "singletons": n_single,
        "settings": graph.get("settings", {}) or {},
        "drift": {
            "n_chunks_seen": drift.get("n_chunks_seen", 0),
            "n_chunks_rejected": drift.get("n_chunks_rejected", 0),
            "rejected_chunks": drift.get("rejected_chunks", []),
            "cumulative_translation_m": drift.get("cumulative_translation_m"),
            "cumulative_rotation_deg": drift.get("cumulative_rotation_deg"),
            "warnings": drift.get("warnings", []),
        },
        "frames_root": str(frames_root) if frames_root else None,
        # intrinsics in image pixels per chunk, when the builder persisted them
        # (graph.metadata["geometry"]); enables the exact reprojection check.
        "geometry": {
            str(cid): {"image_size": g.get("image_size"), "intrinsics_image_px": g.get("intrinsics_image_px")}
            for cid, g in ((graph.get("metadata") or {}).get("geometry") or {}).items()
            if isinstance(g, dict) and g.get("intrinsics_image_px")
        },
        "has_images": False,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }

    s = GraphSummary(
        meta=meta, nodes=nodes, tl=tl, places=places, frames=frames, edges=edges, labels=labels,
        anchor=np.asarray(anchors, dtype=float).reshape(-1, 3),
        obs_count=np.asarray(obs_counts, dtype=int),
        spread=np.asarray(spreads, dtype=float),
        obs_pcam=np.asarray(pcam_rows, dtype=float).reshape(-1, 3),
        obs_uv=np.asarray(uv_rows, dtype=float).reshape(-1, 2),
        obs_valid=np.asarray(valid_flags, dtype=bool),
        obs_ref=obs_ref,
        obs_bbox=np.asarray(bbox_rows, dtype=float).reshape(-1, 4),
        obs_chunk=obs_chunk,
    )
    run_checks(s)
    return s


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
def _same_label_near_pairs(s: GraphSummary) -> tuple[list[tuple[float, int, int, float]], int]:
    """Same-label node pairs closer than the label's merge threshold.

    Uses the same full 3-D anchor distance and the same per-label thresholds
    as ``SceneGraph._find_match``, so every returned pair is an association the
    builder would have accepted had the observations co-occurred.  A KD-tree
    keeps this tractable for labels with tens of thousands of nodes.
    """
    from scipy.spatial import cKDTree

    settings = s.meta["settings"]
    default_thr = float(settings.get("merge_threshold_m", 0.5))
    overrides = settings.get("label_merge_thresholds_m") or {}
    by_label: dict[str, list[int]] = defaultdict(list)
    for i, n in enumerate(s.nodes):
        by_label[n["label"]].append(i)
    parent = list(range(len(s.nodes)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pairs: list[tuple[float, int, int, float]] = []
    for label, idxs in by_label.items():
        if len(idxs) < 2:
            continue
        thr = label_merge_threshold(label, default=default_thr, overrides=overrides)
        pts = s.anchor[idxs]
        for a, b in cKDTree(pts).query_pairs(r=thr, output_type="ndarray"):
            i, j = idxs[a], idxs[b]
            pairs.append((float(np.linalg.norm(pts[a] - pts[b])), i, j, thr))
            parent[find(i)] = find(j)
    pairs.sort()
    sizes = Counter(find(i) for i in range(len(s.nodes)))
    return pairs, sum(1 for c in sizes.values() if c >= 2)


def _check_reprojection(s: GraphSummary) -> dict[str, Any] | None:
    """Project every stored ``p_cam`` with the builder's own intrinsics.

    Graphs built with the image/depth-grid mapping persist their intrinsics in
    ``metadata["geometry"]`` and a consistent observation lands inside its
    detection box, so this is the exact regression test for that bug — no
    field-of-view assumption, unlike :func:`_check_bearing`.
    """
    geo = s.meta.get("geometry") or {}
    usable = np.array([bool(ok) and c is not None and str(c) in geo for ok, c in zip(s.obs_valid, s.obs_chunk)], dtype=bool)
    if not usable.any():
        return None
    u = np.full(len(usable), np.nan)
    v = np.full(len(usable), np.nan)
    for i in np.where(usable)[0]:
        k = np.asarray(geo[str(s.obs_chunk[i])]["intrinsics_image_px"], dtype=float)
        x, y, z = s.obs_pcam[i]
        if z > 0 and k[0, 0] > 0 and k[1, 1] > 0:
            u[i] = k[0, 0] * x / z + k[0, 2]
            v[i] = k[1, 1] * y / z + k[1, 2]
    bb = s.obs_bbox
    finite = np.isfinite(u) & np.isfinite(v)
    tol = 2.0  # px
    inside = finite & (u >= bb[:, 0] - tol) & (u <= bb[:, 2] + tol) & (v >= bb[:, 1] - tol) & (v <= bb[:, 3] + tol)
    n = int(usable.sum())
    rate = float(inside.sum()) / max(n, 1)
    # how far outside, in units of the box's own size
    dx = np.maximum(np.maximum(bb[:, 0] - u, u - bb[:, 2]), 0) / np.maximum(bb[:, 2] - bb[:, 0], 1.0)
    dy = np.maximum(np.maximum(bb[:, 1] - v, v - bb[:, 3]), 0) / np.maximum(bb[:, 3] - bb[:, 1], 1.0)
    out = np.nanmax(np.stack([dx, dy]), axis=0)
    s.metrics["reproj_inside_pct"] = _r(rate * 100, 1)
    status = "ok" if rate >= 0.97 else "warn" if rate >= 0.90 else "fail"
    worst = [i for i in np.argsort(-np.nan_to_num(out, nan=-1.0)) if finite[i] and not inside[i]][:12]
    return {
        "id": "reprojection", "status": status,
        "title": "Reprojection with the builder's intrinsics",
        "summary": f"{int(inside.sum())}/{n} stored points ({rate:.1%}) project back inside their detection box",
        "lines": [
            f"Intrinsics persisted per chunk in graph.metadata.geometry (image pixels); {len(geo)} chunk(s), "
            f"image {s.meta['image_w']:.0f}×{s.meta['image_h']:.0f}.",
            "A box-centre estimate lands on the box centre, a mask-centroid estimate inside the mask; points "
            "outside mean the depth grid and the detection pixels were mixed up when the graph was built.",
        ],
        "items": [
            {"nodes": [s.obs_ref[i][0]],
             "text": f"projects to ({u[i]:.0f}, {v[i]:.0f}) px, box [{bb[i, 0]:.0f}, {bb[i, 1]:.0f}, {bb[i, 2]:.0f}, "
                     f"{bb[i, 3]:.0f}], {out[i]:.1f} box widths outside"}
            for i in worst
        ],
    }


def _check_bearing(s: GraphSummary) -> dict[str, Any] | None:
    """Do the stored camera-frame points lie on the rays through their boxes?

    For a pinhole camera ``x/z = (u - cx)/fx``.  Fitting that line to the
    stored ``p_cam`` against the detection-box centres recovers the principal
    point the unprojection *actually* used — no knowledge of the true
    intrinsics is needed to notice that it sits at, say, 13% of the image
    width instead of the centre, which is what happens when boxes are in
    full-resolution pixels but the intrinsics / depth map come from a
    lower-resolution backend.
    """
    ok = s.obs_valid
    if int(ok.sum()) < 20:
        return None
    pc, uv = s.obs_pcam[ok], s.obs_uv[ok]
    z = pc[:, 2]
    good = z > 0
    if int(good.sum()) < 20:
        return None
    ax_, bx_, r2x = _fit_line(uv[good, 0], pc[good, 0] / z[good])
    ay_, by_, r2y = _fit_line(uv[good, 1], pc[good, 1] / z[good])
    cx_, cy_ = _safe_div(-bx_, ax_), _safe_div(-by_, ay_)
    fx_, fy_ = _safe_div(1.0, ax_), _safe_div(1.0, ay_)
    W, H = float(s.meta["image_w"]), float(s.meta["image_h"])
    bearing_h = np.degrees(np.arctan2(pc[:, 0], z))
    bearing_v = np.degrees(np.arctan2(pc[:, 1], z))
    mx = np.abs(uv[:, 0] - W / 2) > 0.05 * W
    my = np.abs(uv[:, 1] - H / 2) > 0.05 * H
    viol_lr = float(np.mean(np.sign(pc[mx, 0]) != np.sign(uv[mx, 0] - W / 2))) if mx.any() else 0.0
    viol_ud = float(np.mean(np.sign(pc[my, 1]) != np.sign(uv[my, 1] - H / 2))) if my.any() else 0.0
    bh_med, bv_med = float(np.median(bearing_h)), float(np.median(bearing_v))
    s.metrics.update({
        "implied_cx_pct": _r(_safe_div(cx_, W) * 100, 1), "implied_cy_pct": _r(_safe_div(cy_, H) * 100, 1),
        "implied_fx_px": _r(fx_, 0), "implied_fy_px": _r(fy_, 0),
        "fit_r2_x": _r(r2x, 4), "fit_r2_y": _r(r2y, 4),
        "viol_lr_pct": _r(viol_lr * 100, 1), "viol_ud_pct": _r(viol_ud * 100, 1),
        "bearing_h_med_deg": _r(bh_med, 1), "bearing_v_med_deg": _r(bv_med, 1),
    })

    consistent = r2x > 0.9 and r2y > 0.9 and np.isfinite(cx_) and np.isfinite(cy_)
    cxr, cyr = _safe_div(cx_, W), _safe_div(cy_, H)
    centred = abs(cxr - 0.5) < 0.08 and abs(cyr - 0.5) < 0.08
    if not consistent:
        status = "fail"
        summary = f"stored 3-D directions do not follow the detection pixels (fit R² x={r2x:.2f}, y={r2y:.2f})"
    elif not centred:
        status = "fail"
        summary = f"implied principal point at x={cxr * 100:.0f}%, y={cyr * 100:.0f}% of the image (expected ≈50%)"
    else:
        status = "ok"
        summary = f"implied principal point at x={cxr * 100:.0f}%, y={cyr * 100:.0f}% of the image"

    lines = [
        f"{int(ok.sum())} observations carry p_cam and a detection box "
        f"({W:.0f}×{H:.0f} px image).  Least-squares fit of the stored points: "
        f"x/z = (u − {cx_:.0f})/{fx_:.0f}, y/z = (v − {cy_:.0f})/{fy_:.0f}  (R² {r2x:.3f} / {r2y:.3f}).",
        f"horizontal bearing atan2(x, z): median {bh_med:+.0f}°, 5–95% [{np.percentile(bearing_h, 5):+.0f}°, "
        f"{np.percentile(bearing_h, 95):+.0f}°]  (a centred camera gives ≈0°).",
        f"vertical bearing atan2(y, z): median {bv_med:+.0f}°, 5–95% [{np.percentile(bearing_v, 5):+.0f}°, "
        f"{np.percentile(bearing_v, 95):+.0f}°]  (+ is below the optical axis).",
        f"detections clearly off-centre whose stored point is on the other side of the camera: "
        f"{viol_lr:.0%} left/right, {viol_ud:.0%} up/down.",
    ]
    if status == "fail":
        lines.append(
            "Likely cause: the unprojection mixed coordinate systems — detection boxes / masks in "
            "full-resolution pixels with a depth map and intrinsics from a lower-resolution backend "
            "(e.g. SCAL3R at 518×378). Every p_cam, p_world, ego-centric relation and the spatial "
            "merge gate inherit the error; the graphs need to be rebuilt, not re-visualised."
        )

    # Most glaring examples: a large image offset with a flipped sign.
    items = []
    idx_all = np.where(ok)[0]
    off = uv[:, 0] - W / 2
    flipped = np.where((np.sign(pc[:, 0]) != np.sign(off)) & (np.abs(off) > 0.25 * W))[0]
    for k in flipped[np.argsort(-np.abs(off[flipped]))][:12]:
        ni, oj = s.obs_ref[idx_all[k]]
        items.append({
            "nodes": [ni],
            "text": f"box centre u={uv[k, 0]:.0f} px ({'left' if off[k] < 0 else 'right'} of centre) but "
                    f"p_cam.x = {pc[k, 0]:+.1f} m ({'right' if pc[k, 0] > 0 else 'left'} of camera), "
                    f"z = {z[k]:.2f} m, frame {s.nodes[ni]['obs'][oj][1]}",
        })

    # Scatter for the plot: image column vs. stored horizontal bearing.
    sample = idx_all if len(idx_all) <= 1500 else np.linspace(0, len(idx_all) - 1, 1500).astype(int)
    pts = sorted([[float(uv[k, 0] / W), float(bearing_h[k])] for k in sample])
    u_line = np.linspace(0.0, W, 33)
    fit_curve = [[float(u / W), float(np.degrees(np.arctan(ax_ * u + bx_)))] for u in u_line]

    return {
        "id": "bearing", "status": status,
        "title": "Intrinsics / pixel-coordinate consistency",
        "summary": summary,
        "lines": lines,
        "items": items,
        "plot": {
            "points": pts, "line": fit_curve, "vline": 0.5,
            "xlabel": "detection box centre u / image width",
"ylabel": "horizontal bearing (°)",
            "xlim": [0.0, 1.0], "ylim": [-90.0, 90.0],
            "legend": ["observations", "fitted pinhole line", "image centre"],
        },
    }


def run_checks(s: GraphSummary) -> list[dict[str, Any]]:
    """Run every sanity check and store the results on ``s.checks``."""
    m = s.meta
    checks: list[dict[str, Any]] = []
    n_nodes, n_obs = m["n_nodes"], m["n_obs"]

    reprojection = _check_reprojection(s)
    if reprojection:
        checks.append(reprojection)
    bearing = _check_bearing(s)
    if bearing:
        checks.append(bearing)

    # --- fragmentation / duplication ----------------------------------------
    single = int((s.obs_count == 1).sum())
    pairs, clusters = _same_label_near_pairs(s)
    frag = (n_nodes > 0 and single / n_nodes > 0.5) or len(pairs) > 0.1 * n_nodes
    checks.append({
        "id": "fragmentation", "status": "warn" if frag else "ok",
        "title": "Node fragmentation / duplication",
        "summary": f"{n_nodes} nodes for {n_obs} observations · {single} singletons "
                   f"({_pct(single, n_nodes)}) · {len(pairs)} same-label pairs inside the merge radius",
        "lines": [
            f"observations per node: mean {n_obs / max(n_nodes, 1):.2f}, max {int(s.obs_count.max()) if n_nodes else 0}; "
            f"{n_nodes - single} nodes were observed more than once.",
            f"same-label node pairs closer than their label's merge threshold: {len(pairs)} in {clusters} clusters "
            "— these would have merged into one node, so they are either duplicates or movable objects.",
            "A high singleton share is expected when objects are only ever seen in one frame; it is a "
            "problem when the same object was clearly visible in many frames.",
        ],
        "items": [{"text": f"{d:.2f} m apart (merge threshold {thr:.2f} m) · {s.nodes[i]['label']}", "nodes": [i, j]}
                  for d, i, j, thr in pairs[:20]],
    })

    # --- observation spread around the anchor --------------------------------
    multi = s.obs_count >= 2
    far = np.where(s.spread > 1.0)[0]
    far = far[np.argsort(-s.spread[far])]
    checks.append({
        "id": "spread", "status": "warn" if len(far) else "ok",
        "title": "Observation spread around the node anchor",
        "summary": f"{len(far)} nodes with an observation more than 1.0 m from their anchor",
        "lines": [
            f"largest anchor→observation distance over nodes with ≥2 observations: median "
            f"{float(np.median(s.spread[multi])) if multi.any() else 0.0:.2f} m, 95% "
            f"{float(np.percentile(s.spread[multi], 95)) if multi.any() else 0.0:.2f} m. "
            "Static objects should stay well inside their merge threshold.",
        ],
        "items": [{"text": f"spread {s.spread[i]:.2f} m over {s.nodes[i]['n']} observations, "
                           f"{len(s.nodes[i]['tracks'])} track id(s)", "nodes": [int(i)]} for i in far[:20]],
    })

    # --- depth / height plausibility ----------------------------------------
    if s.obs_valid.any():
        pc = s.obs_pcam[s.obs_valid]
        z, y = pc[:, 2], pc[:, 1]
        share = float(np.mean(np.abs(y) > 3.0))
        y_med = float(np.median(y))
        checks.append({
            "id": "depth", "status": "warn" if (y_med > 1.0 or share > 0.1) else "ok",
            "title": "Depth / height plausibility (camera frame, y down)",
            "summary": f"depth median {float(np.median(z)):.2f} m · vertical offset median {y_med:+.2f} m "
                       f"· {share:.0%} of points beyond ±3 m in y",
            "lines": [
                f"p_cam.z: 95% {float(np.percentile(z, 95)):.2f} m, max {float(z.max()):.1f} m; "
                f"{int((z > 15).sum())} observations beyond 15 m, {int((z < 0.15).sum())} closer than 0.15 m.",
                f"p_cam.y (+ down): 5–95% [{float(np.percentile(y, 5)):+.2f} m, {float(np.percentile(y, 95)):+.2f} m]. "
                "A wearable camera ~1.5 m above the floor sees most objects within about −1 … +1.5 m.",
            ],
        })

    # --- trajectory ----------------------------------------------------------
    d = m["drift"]
    if m["n_timeline"]:
        dur = max(m["duration_s"], 1e-6)
        rejected = [c for c, _r_ in d["rejected_chunks"]] if isinstance(d["rejected_chunks"], list) else []
        status = "ok"
        if d["n_chunks_rejected"]:  # rejected chunks drop every observation of that chunk
            status = "fail"
        elif d["warnings"] or m["max_step_m"] > 2.0:
            status = "warn"
        checks.append({
            "id": "trajectory", "status": status,
            "title": "Ego trajectory / pose propagation",
            "summary": f"{m['n_timeline']} poses · {m['path_m']:.1f} m in {m['duration_s']:.0f} s "
                       f"({m['path_m'] / dur:.2f} m/s) · largest step {m['max_step_m']:.2f} m",
            "lines": [
                f"chunks seen / rejected: {d['n_chunks_seen']} / {d['n_chunks_rejected']}"
                + (f" (rejected: {rejected})" if rejected else ""),
                f"cumulative anchor translation {d['cumulative_translation_m'] or 0:.1f} m, rotation "
                f"{d['cumulative_rotation_deg'] or 0:.0f}° (per-chunk drift telemetry)",
            ] + [f"⚠ {w}" for w in d["warnings"]],
        })
    else:
        checks.append({
            "id": "trajectory", "status": "info",
            "title": "Ego trajectory / pose propagation",
            "summary": "no ego_pose_timeline in graph.metadata",
            "lines": ["Without the timeline the map cannot draw the camera path or the FOV wedge."],
        })

    # --- places --------------------------------------------------------------
    n_places = len(s.places)
    room_like = sum(1 for p in s.places if p["label"].strip().lower() in _ROOM_WORDS)
    single_member = sum(1 for p in s.places if len(p["m"]) <= 1)
    biggest = sorted(s.places, key=lambda p: -len(p["m"]))[:12]
    checks.append({
        "id": "places", "status": "info",
        "title": "Place nodes",
        "summary": f"{n_places} places · {single_member} with a single member · "
                   f"{room_like} labelled with a room / scene name",
        "lines": [
            "Place labels come from a majority vote over member object labels (scene_tag counts double), "
            "so they tend to be object names rather than room types."
        ],
        "items": [{"text": f"“{p['label']}” · {len(p['m'])} nodes", "nodes": p["m"][:8]} for p in biggest],
    })

    # --- keyframes -----------------------------------------------------------
    if m["n_frames"] == 0:
        checks.append({
            "id": "keyframes", "status": "info", "title": "Keyframes",
            "summary": "no keyframes referenced by the graph", "lines": [],
        })
    else:
        checks.append({
            "id": "keyframes", "status": "warn" if m["n_frames_missing"] else "ok", "title": "Keyframes",
            "summary": f"{m['n_frames']} keyframes · {m['n_frames_missing']} not found",
            "lines": [f"resolved against frames_root = {m['frames_root'] or '(none given; absolute paths only)'}"],
        })

    # --- label table ---------------------------------------------------------
    top = s.labels[:40]
    checks.append({
        "id": "labels", "status": "info", "title": "Labels",
        "summary": f"{len(s.labels)} labels · {m['n_edges_near']} near edges · {m['n_in_place']} in_place edges",
        "lines": [],
        "table": {
            "cols": ["label", "nodes", "observations", "singletons"],
            "rows": [[L["label"], L["nodes"], L["obs"], L["singletons"]] for L in top],
            "colors": [L["color"] for L in top],
        },
    })

    s.checks = checks
    return checks


def check_counts(s: GraphSummary) -> dict[str, int]:
    """``{"fail": n, "warn": n}`` over the checks of ``s``."""
    c = Counter(ch["status"] for ch in s.checks)
    return {"fail": c.get("fail", 0), "warn": c.get("warn", 0)}


# ---------------------------------------------------------------------------
# Thumbnails
# ---------------------------------------------------------------------------
def _pil():
    """Lazy Pillow import; returns ``(Image, ImageDraw, ImageFont)``."""
    from PIL import Image, ImageDraw, ImageFont

    return Image, ImageDraw, ImageFont


def _jpeg_uri(im: Any, quality: int) -> str:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=int(quality), optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def embed_images(
    s: GraphSummary,
    *,
    context_width: int | None = None,
    crop_size: int | None = None,
    quality: int = 75,
) -> None:
    """Inline keyframe context images and per-observation crops into ``s``.

    Sizes default by observation count so that even 10k-observation graphs
    stay around a 50 MB HTML file.  ``context_width=0`` / ``crop_size=0``
    disable the two image kinds independently.
    """
    n_obs = s.meta["n_obs"]
    if context_width is None:
        context_width = 640 if n_obs <= 3000 else 512 if n_obs <= 7000 else 448
    if crop_size is None:
        crop_size = 160 if n_obs <= 3000 else 128 if n_obs <= 7000 else 96
    if crop_size > 0 and n_obs > 40000:
        # Tens of thousands of crops would make a multi-hundred-MB page; keep the
        # frame thumbnails and let the user embed crops with an explicit size.
        print(f"[scene_report] info: {n_obs} observations — skipping per-observation crops (pass --crop-size to force)")
        crop_size = 0
    if context_width <= 0 and crop_size <= 0:
        return
    Image, ImageDraw, ImageFont = _pil()

    try:
        font = ImageFont.load_default(size=12)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()

    thumb_w = 96
    errors: dict[str, int] = {}
    crop_cache: dict[tuple[int, tuple[int, int, int, int]], str | None] = {}
    for f in s.frames:
        f["dets"].sort(key=lambda det: (det[0], det[1]))
        if not f["file"]:
            continue
        try:
            with Image.open(f["file"]) as img:
                img.load()
                w, h = img.size
                if context_width > 0 or crop_size > 0:
                    rgb = img.convert("RGB")
                    if context_width > 0:
                        k = context_width / w
                        small = rgb.resize((context_width, max(1, round(h * k))), Image.BILINEAR)
                        draw = ImageDraw.Draw(small)
                        for node_idx, obs_j, *_ in f["dets"]:
                            row = s.nodes[node_idx]["obs"][obs_j]
                            x1, y1, x2, y2 = row[_OBS_BBOX]
                            color = s.nodes[node_idx]["color"]
                            draw.rectangle([x1 * k, y1 * k, x2 * k, y2 * k], outline=color, width=2)
                            tag = f"#{node_idx}"
                            tb = draw.textbbox((0, 0), tag, font=font)
                            tw, th = tb[2] - tb[0], tb[3] - tb[1]
                            tx, ty = x1 * k, y1 * k - th - 4
                            if ty < 0:
                                ty = y1 * k + 2
                            draw.rectangle([tx, ty, tx + tw + 4, ty + th + 3], fill=color)
                            draw.text((tx + 2, ty + 1), tag, fill="white", font=font)
                        f["ctx"] = _jpeg_uri(small, quality)
                        f["thumb"] = _jpeg_uri(rgb.resize((thumb_w, max(1, round(h * thumb_w / w))), Image.BILINEAR), 60)
                    if crop_size > 0:
                        for node_idx, obs_j, *_ in f["dets"]:
                            row = s.nodes[node_idx]["obs"][obs_j]
                            key = (node_idx, tuple(int(round(v)) for v in row[_OBS_BBOX]))
                            if key not in crop_cache:
                                crop_cache[key] = _crop_uri(rgb, row[_OBS_BBOX], crop_size, quality, s.nodes[node_idx]["color"])
                            row[_OBS_CROP] = crop_cache[key]
        except Exception as exc:  # unreadable / corrupt keyframe: report as missing
            f["file"] = None
            f["ctx"] = f["thumb"] = None
            errors.setdefault(f"{type(exc).__name__}: {exc}", 0)
            errors[f"{type(exc).__name__}: {exc}"] += 1
    s.meta["has_images"] = any(f["ctx"] for f in s.frames)
    s.meta["n_frames_missing"] = sum(1 for f in s.frames if not f["file"])
    for msg, n in errors.items():
        print(f"[scene_report] warning: {n} keyframe(s) could not be embedded ({msg})")


def _crop_uri(img: Any, bbox: list[float], size: int, quality: int, color: str) -> str | None:
    Image, ImageDraw, _font = _pil()
    x1, y1, x2, y2 = bbox
    w, h = img.size
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    mx, my = bw * 0.15, bh * 0.15
    box = (max(0, int(x1 - mx)), max(0, int(y1 - my)), min(w, int(x2 + mx) + 1), min(h, int(y2 + my) + 1))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    crop = img.crop(box)
    scale = min(1.0, size / max(crop.size))
    if scale < 1.0:
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.BILINEAR)
    crop = crop.convert("RGB")
    draw = ImageDraw.Draw(crop)
    draw.rectangle([(x1 - box[0]) * scale, (y1 - box[1]) * scale, (x2 - box[0]) * scale, (y2 - box[1]) * scale],
                   outline=color, width=1)
    return _jpeg_uri(crop, quality)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#f5f6f8;--panel:#fff;--line:#dfe3e8;--text:#1f2430;--muted:#6b7280;--fail:#c62828;--warn:#9a5b00;--ok:#1b7f3b}
*{box-sizing:border-box}
html,body{margin:0;height:100%;font:13px/1.45 -apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;color:var(--text);background:var(--bg)}
#app{display:grid;grid-template-rows:auto minmax(0,1fr) auto;height:100vh}
header{display:flex;align-items:center;gap:8px 16px;padding:7px 14px;background:var(--panel);border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:15px;margin:0;white-space:nowrap}
.chips{display:flex;gap:6px;flex-wrap:wrap;align-items:center;flex:1;min-width:200px}
.chip{background:#eef1f5;border:1px solid var(--line);border-radius:12px;padding:1px 9px;font-size:12px;white-space:nowrap}
.chip.fail{color:var(--fail);border-color:#e8b4b4;background:#fdeeee}
.chip.warn{color:var(--warn);border-color:#e6cfa8;background:#fff6e3}
#search{margin-left:auto;padding:4px 8px;border:1px solid var(--line);border-radius:6px;font:inherit;width:220px}
main{display:grid;grid-template-columns:minmax(0,1fr) 400px;min-height:0}
.left{display:flex;flex-direction:column;min-width:0;min-height:0}
.tabs{display:flex;gap:2px;padding:6px 10px 0;background:var(--panel);border-bottom:1px solid var(--line)}
.tab{padding:5px 13px;border:1px solid transparent;border-bottom:none;border-radius:6px 6px 0 0;cursor:pointer;color:var(--muted);user-select:none;white-space:nowrap}
.tab:hover{color:var(--text)}
.tab.active{background:#fff;border-color:var(--line);color:var(--text);font-weight:600}
.tab .bad{color:var(--fail);font-weight:600}
.tab .wrn{color:var(--warn);font-weight:600}
.view{flex:1;min-height:0;display:none;background:#fff}
.view.active{display:block}
#view-map{position:relative}
#map{position:absolute;inset:0;display:block;cursor:crosshair}
.tip{position:fixed;display:none;pointer-events:none;background:rgba(20,24,32,.93);color:#fff;padding:5px 8px;border-radius:5px;font-size:12px;z-index:10;max-width:320px}
.map-help{position:absolute;left:10px;bottom:8px;font-size:11px;color:var(--muted);pointer-events:none}
.scroll{height:100%;overflow:auto;padding:12px 14px}
aside{min-height:0;overflow:auto;padding:12px 14px;background:var(--panel);border-left:1px solid var(--line)}
footer{display:flex;align-items:center;gap:6px 16px;padding:6px 14px;background:var(--panel);border-top:1px solid var(--line);flex-wrap:wrap;font-size:12px}
footer label{display:inline-flex;align-items:center;gap:4px;white-space:nowrap}
footer .layers{display:inline-flex;gap:10px;flex-wrap:wrap}
.btn{font:inherit;padding:2px 10px;border:1px solid var(--line);border-radius:6px;background:#fff;cursor:pointer}
.btn:hover{background:#eef2f6}
.mini{font:inherit;font-size:11px;padding:0 6px;border:1px solid var(--line);border-radius:4px;background:#fff;cursor:pointer}
.muted{color:var(--muted)}
.swatch{display:inline-block;width:10px;height:10px;border-radius:50%;vertical-align:-1px;margin-right:5px}
.dhead{display:flex;align-items:center;gap:6px;margin-bottom:8px;font-size:15px}
.dhead .mini{margin-left:0}
.dhead .grow{flex:1}
table.kv{border-collapse:collapse;width:100%;margin-bottom:10px}
table.kv td{padding:2px 4px;vertical-align:top;border-bottom:1px solid #eef1f4}
table.kv td:first-child{color:var(--muted);white-space:nowrap;width:42%}
.crops{display:grid;grid-template-columns:repeat(auto-fill,minmax(104px,1fr));gap:6px;margin:6px 0 10px}
.crops figure{margin:0;border:1px solid var(--line);border-radius:4px;overflow:hidden;background:#fafafa;cursor:pointer}
.crops img{display:block;width:100%;height:84px;object-fit:cover}
.crops figcaption{font-size:10px;padding:2px 4px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
table.tbl{border-collapse:collapse;width:100%;font-size:12px;margin:6px 0 10px}
table.tbl th,table.tbl td{padding:2px 6px;text-align:right;border-bottom:1px solid #eef1f4;white-space:nowrap}
table.tbl th{color:var(--muted);font-weight:600}
table.tbl td:first-child,table.tbl th:first-child{text-align:left}
td.cell-label i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;vertical-align:-1px}
details{margin-top:8px}
pre{background:#f6f8fa;border:1px solid var(--line);border-radius:4px;padding:6px;font-size:11px;overflow:auto;max-height:340px}
.legend h3,.matches h3{margin:4px 0 6px;font-size:13px}
.lg{display:flex;align-items:center;gap:4px;padding:1px 0}
.lg a{color:var(--text);text-decoration:none;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.lg a:hover{text-decoration:underline}
.nref{display:inline-block;font-size:11px;padding:0 5px;border:1px solid;border-radius:3px;background:#fff;color:var(--text);text-decoration:none;margin:1px 2px 1px 0;white-space:nowrap}
.nref:hover{background:#f0f4f8}
.label-group{margin-bottom:18px}
.label-group h2{font-size:14px;margin:0 0 6px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(112px,1fr));gap:8px}
.card{border:1px solid;border-radius:5px;overflow:hidden;background:#fff;cursor:pointer;padding:2px}
.card:hover{box-shadow:0 0 0 2px #ffd54f}
.card.sel{box-shadow:0 0 0 3px #ffb300}
.card img{display:block;width:100%;height:80px;object-fit:cover}
.card .cap{font-size:10px;padding:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.noimg{background:#eef1f5;color:var(--muted);font-size:11px}
#view-frames{display:none;flex-direction:column}
#view-frames.active{display:flex}
.stage{flex:1;min-height:0;display:flex;align-items:center;justify-content:center;overflow:auto;padding:10px}
.frame-box{position:relative;display:inline-block;line-height:0;overflow:hidden}
.frame-box img{max-width:100%;max-height:calc(100vh - 320px);display:block}
#frameSvg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
#frameHot{position:absolute;inset:0;line-height:normal}
.hot{position:absolute;border:2px solid;cursor:pointer}
.hot:hover{box-shadow:0 0 0 2px #ffd54f inset}
.frame-cap{text-align:center;padding:4px 10px;font-size:12px}
.filmstrip{display:flex;gap:4px;overflow-x:auto;padding:6px 10px;border-top:1px solid var(--line);background:var(--panel);flex:0 0 auto}
.thumb{flex:0 0 auto;width:88px;height:50px;border:2px solid transparent;border-radius:3px;overflow:hidden;cursor:pointer;background:#eef1f5;color:var(--muted);font-size:11px;display:flex;align-items:center;justify-content:center}
.thumb img{width:100%;height:100%;object-fit:cover;display:block}
.thumb.on{border-color:#ffb300}
.fnav{display:flex;gap:8px;align-items:center;padding:4px 10px;border-top:1px solid var(--line);background:var(--panel);font-size:12px}
.check{border:1px solid var(--line);border-radius:6px;margin-bottom:10px;background:#fff}
.check-head{display:flex;align-items:baseline;gap:8px;padding:7px 10px;cursor:pointer}
.check-head .dot{width:10px;height:10px;border-radius:50%;flex:0 0 auto;align-self:center}
.fail .dot{background:var(--fail)}
.warn .dot{background:#e09b00}
.ok .dot{background:var(--ok)}
.info .dot{background:#9aa3ad}
.check-head .sum{color:var(--muted);font-size:12px}
.fail .check-head b{color:var(--fail)}
.warn .check-head b{color:var(--warn)}
.check-body{padding:0 12px 10px 28px;border-top:1px solid #eef1f4}
.lines{margin:6px 0;padding-left:16px}
.lines li{margin:2px 0}
.item{padding:2px 0;border-bottom:1px dotted #eef1f4}
.item .refs{display:inline-block;min-width:170px;vertical-align:top}
canvas.plot{border:1px solid var(--line);margin:6px 0;max-width:100%}
@media (max-width:900px){main{grid-template-columns:1fr}aside{display:none}}
</style>
</head>
<body>
<div id="app">
  <header>
    <h1 id="title"></h1>
    <div class="chips" id="chips"></div>
    <input id="search" type="search" placeholder="filter by label, e.g. person" autocomplete="off">
  </header>
  <main>
    <section class="left">
      <nav class="tabs" id="tabs"></nav>
      <div class="view active" id="view-map"><canvas id="map"></canvas><div class="tip" id="tip"></div><div class="map-help">drag: pan · wheel: zoom · click: select · double-click: frame bulk (shift: everything)</div></div>
      <div class="view" id="view-labels"><div class="scroll" id="labels"></div></div>
      <div class="view" id="view-frames">
        <div class="stage"><div class="frame-box" id="frameBox"><img id="frameImg" alt=""><svg id="frameSvg" preserveAspectRatio="none"></svg><div id="frameHot"></div></div></div>
        <div class="frame-cap" id="frameCap"></div>
        <div class="filmstrip" id="filmstrip"></div>
        <div class="fnav"><button class="btn" id="fPrev">← prev</button><button class="btn" id="fNext">next →</button><span class="muted" id="fPos"></span><label><input type="checkbox" id="reproj" checked> reproject stored p_cam <span class="muted">(centred camera, assumed FOV)</span></label></div>
      </div>
      <div class="view" id="view-check"><div class="scroll" id="checks"></div></div>
    </section>
    <aside id="detail"></aside>
  </main>
  <footer id="controls"></footer>
</div>
<script type="application/json" id="sg-data">__DATA_JSON__</script>
<script>
(function () {
  'use strict';
  var D = JSON.parse(document.getElementById('sg-data').textContent);
  var NODES = D.nodes, TL = D.tl, FR = D.frames, PLACES = D.places;
  var T_MAX = D.meta.t_max || 0;
  var placeById = {};
  PLACES.forEach(function (p) { placeById[p.id] = p; });

  var S = {
    tab: 'map', sel: -1, hov: -1, t: T_MAX, fov: 90, colorBy: 'label', q: '', match: null,
    layers: { traj: true, nodes: true, obs: false, edges: false, places: true, labels: false },
    view: { cx: 0, cz: 0, k: 20 }, framePos: 0, playing: false
  };

  // ---------- small helpers ----------
  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
  function num(v, nd) { return (v === null || v === undefined || isNaN(v)) ? '–' : Number(v).toFixed(nd === undefined ? 2 : nd); }
  function sec(t) { return num(t, 1) + ' s'; }
  function on(n) { return S.t >= T_MAX - 1e-9 || n.first <= S.t + 1e-9; }

  // Index of the last timeline sample at or before t (-1 if none).
  function tlAt(t) {
    var lo = 0, hi = TL.t.length - 1, r = -1;
    while (lo <= hi) { var mid = (lo + hi) >> 1; if (TL.t[mid] <= t + 1e-9) { r = mid; lo = mid + 1; } else { hi = mid - 1; } }
    return r;
  }

  // ---------- colour maps ----------
  function turbo(t) {
    t = clamp(t, 0, 1);
    var r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
    var g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
    var b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.06424233))));
    return 'rgb(' + [r, g, b].map(function (v) { return Math.round(clamp(v, 0, 1) * 255); }).join(',') + ')';
  }
  var VIRIDIS = [[68, 1, 84], [71, 44, 122], [59, 81, 139], [44, 113, 142], [33, 144, 141], [39, 173, 129], [92, 200, 99], [170, 220, 50], [253, 231, 37]];
  function viridis(t) {
    t = clamp(t, 0, 1) * (VIRIDIS.length - 1);
    var i = Math.min(VIRIDIS.length - 2, Math.floor(t)), f = t - i, a = VIRIDIS[i], b = VIRIDIS[i + 1];
    return 'rgb(' + [0, 1, 2].map(function (k) { return Math.round(a[k] + (b[k] - a[k]) * f); }).join(',') + ')';
  }
  // dy = metres below the camera (+down): blue above, red below.
  function heightColor(dy) {
    var t = clamp((dy + 1.5) / 3, 0, 1), a = [33, 102, 172], m = [115, 115, 115], b = [178, 24, 43];
    var lo = t < 0.5 ? a : m, hi = t < 0.5 ? m : b, f = t < 0.5 ? t * 2 : (t - 0.5) * 2;
    return 'rgb(' + [0, 1, 2].map(function (k) { return Math.round(lo[k] + (hi[k] - lo[k]) * f); }).join(',') + ')';
  }
  var MAX_LOGN = Math.log(Math.max(2, D.meta.max_obs_per_node || 2));
  function nodeColor(i) {
    var n = NODES[i];
    if (S.colorBy === 'time') return turbo(T_MAX > 0 ? n.first / T_MAX : 0);
    if (S.colorBy === 'height') return heightColor(n.dy === null ? 0 : n.dy);
    if (S.colorBy === 'obs') return viridis(clamp(Math.log(Math.max(1, n.n)) / MAX_LOGN, 0, 1));
    return n.color;
  }

  // ---------- map canvas ----------
  var cv = $('map'), ctx = cv.getContext('2d'), W = 0, H = 0, DPR = 1;
  function resizeMap() {
    var r = $('view-map').getBoundingClientRect();
    DPR = window.devicePixelRatio || 1;
    W = Math.max(40, r.width); H = Math.max(40, r.height);
    cv.width = Math.round(W * DPR); cv.height = Math.round(H * DPR);
  }
  function sx(x) { return (x - S.view.cx) * S.view.k + W / 2; }
  function sy(z) { return H / 2 - (z - S.view.cz) * S.view.k; }
  function wx(px) { return (px - W / 2) / S.view.k + S.view.cx; }
  function wz(py) { return (H / 2 - py) / S.view.k + S.view.cz; }
  function rad(n) { return 3 + 1.3 * Math.sqrt(n.n); }
  function dimmed(i) { return S.match !== null && !S.match.has(i); }

  function quant(arr, p) { return arr.length ? arr[Math.min(arr.length - 1, Math.floor(p * (arr.length - 1)))] : 0; }

  // Frame the bulk of the graph: the ego path plus the 5–95% box of the node
  // anchors (padded). A handful of far-flung outliers must not squash the map;
  // shift + double-click frames everything.
  function fitView(all) {
    var x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity, any = false;
    function add(px, pz) { any = true; x0 = Math.min(x0, px); x1 = Math.max(x1, px); z0 = Math.min(z0, pz); z1 = Math.max(z1, pz); }
    TL.p.forEach(function (p) { add(p[0], p[2]); });
    var nx = NODES.map(function (n) { return n.p[0]; }).sort(function (a, b) { return a - b; });
    var nz = NODES.map(function (n) { return n.p[2]; }).sort(function (a, b) { return a - b; });
    var ax = all ? 0 : 0.05, bx = all ? 1 : 0.95;
    if (nx.length) {
      var w = Math.max(quant(nx, bx) - quant(nx, ax), 2), h = Math.max(quant(nz, bx) - quant(nz, ax), 2);
      var cx_ = (quant(nx, bx) + quant(nx, ax)) / 2, cz_ = (quant(nz, bx) + quant(nz, ax)) / 2;
      add(cx_ - 0.65 * w, cz_ - 0.65 * h); add(cx_ + 0.65 * w, cz_ + 0.65 * h);
    }
    if (!any) { x0 = x1 = z0 = z1 = 0; }
    if (x1 - x0 < 2) { x0 -= 1; x1 += 1; }
    if (z1 - z0 < 2) { z0 -= 1; z1 += 1; }
    S.view.k = Math.min(W * 0.9 / (x1 - x0), H * 0.9 / (z1 - z0));
    S.view.cx = (x0 + x1) / 2; S.view.cz = (z0 + z1) / 2;
  }

  function drawGrid() {
    var step = 100, cands = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100], i, x, z, px, py;
    for (i = 0; i < cands.length; i++) { step = cands[i]; if (step * S.view.k >= 55) break; }
    ctx.lineWidth = 1; ctx.font = '10px sans-serif';
    for (x = Math.floor(wx(0) / step) * step; x <= wx(W); x += step) {
      px = Math.round(sx(x)) + 0.5;
      ctx.strokeStyle = Math.abs(x) < step / 2 ? '#9aa3ad' : '#e6e9ed';
      ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, H); ctx.stroke();
      if (Math.abs(x) >= step / 2) { ctx.fillStyle = '#9aa3ad'; ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillText(step < 1 ? x.toFixed(1) : String(Math.round(x)), px + 2, 2); }
    }
    for (z = Math.floor(wz(H) / step) * step; z <= wz(0); z += step) {
      py = Math.round(sy(z)) + 0.5;
      ctx.strokeStyle = Math.abs(z) < step / 2 ? '#9aa3ad' : '#e6e9ed';
      ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(W, py); ctx.stroke();
      if (Math.abs(z) >= step / 2) { ctx.fillStyle = '#9aa3ad'; ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillText(step < 1 ? z.toFixed(1) : String(Math.round(z)), 2, py + 2); }
    }
  }

  function hull(pts) {  // convex hull in the XZ plane (monotone chain)
    if (pts.length < 3) return pts.slice();
    var p = pts.slice().sort(function (a, b) { return a[0] - b[0] || a[1] - b[1]; });
    function cross(o, a, b) { return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]); }
    var lo = [], up = [], i, q;
    p.forEach(function (q) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); });
    for (i = p.length - 1; i >= 0; i--) { q = p[i]; while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
    lo.pop(); up.pop();
    return lo.concat(up);
  }

  function drawPlaces() {
    ctx.setLineDash([4, 3]); ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(31,119,180,0.4)';
    PLACES.forEach(function (p) {
      var hp = hull(p.m.map(function (i) { return [NODES[i].p[0], NODES[i].p[2]]; }));
      ctx.beginPath();
      if (hp.length >= 3) { hp.forEach(function (q, k) { k ? ctx.lineTo(sx(q[0]), sy(q[1])) : ctx.moveTo(sx(q[0]), sy(q[1])); }); ctx.closePath(); }
      else { ctx.arc(sx(p.c[0]), sy(p.c[2]), Math.max(0.5 * S.view.k, 6), 0, 6.2832); }
      ctx.stroke();
    });
    ctx.setLineDash([]);
    ctx.font = 'bold 10px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = 'rgba(31,119,180,0.8)';
    PLACES.forEach(function (p) { ctx.fillText(p.label, sx(p.c[0]), sy(p.c[2])); });
  }

  function drawEdges() {
    ctx.strokeStyle = 'rgba(80,80,80,0.18)'; ctx.lineWidth = 0.8;
    ctx.beginPath();
    D.edges.forEach(function (e) { var a = NODES[e[0]], b = NODES[e[1]]; if (!on(a) || !on(b)) return; ctx.moveTo(sx(a.p[0]), sy(a.p[2])); ctx.lineTo(sx(b.p[0]), sy(b.p[2])); });
    ctx.stroke();
  }

  function drawTrajectory() {
    var P = TL.p, n = P.length, i, px, py;
    if (!n) return;
    ctx.lineCap = 'round';
    for (i = 0; i < n - 1; i++) {
      ctx.lineWidth = 2; ctx.strokeStyle = turbo(T_MAX > 0 ? TL.t[i] / T_MAX : 0);
      ctx.beginPath(); ctx.moveTo(sx(P[i][0]), sy(P[i][2])); ctx.lineTo(sx(P[i + 1][0]), sy(P[i + 1][2])); ctx.stroke();
      if (TL.ch[i] !== TL.ch[i + 1]) {  // chunk boundary
        px = sx(P[i + 1][0]); py = sy(P[i + 1][2]);
        ctx.strokeStyle = '#111'; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(px - 4, py - 4); ctx.lineTo(px + 4, py + 4); ctx.moveTo(px - 4, py + 4); ctx.lineTo(px + 4, py - 4); ctx.stroke();
      }
    }
    [[P[0], '#2ca02c', 'S'], [P[n - 1], '#d62728', 'E']].forEach(function (m) {
      px = sx(m[0][0]); py = sy(m[0][2]);
      ctx.fillStyle = m[1]; ctx.beginPath(); ctx.arc(px, py, 7, 0, 6.2832); ctx.fill();
      ctx.fillStyle = '#fff'; ctx.font = 'bold 9px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(m[2], px, py + 0.5);
    });
  }

  // Rays camera → observation for the selected node: shows what each
  // observation actually was looking at.
  function drawRays(i) {
    var n = NODES[i], color = n.color;
    n.obs.forEach(function (row) {
      if (row[14] < 0) return;
      var k = tlAt(row[0] === null ? 0 : row[0]);
      if (!TL.p.length) return;
      k = k < 0 ? 0 : k;
      ctx.strokeStyle = color; ctx.globalAlpha = 0.35; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(sx(TL.p[k][0]), sy(TL.p[k][2])); ctx.lineTo(sx(row[2]), sy(row[4])); ctx.stroke();
      ctx.globalAlpha = 1;
    });
    ctx.strokeStyle = color; ctx.lineWidth = 1.6;
    n.obs.forEach(function (row) {
      var px = sx(row[2]), py = sy(row[4]);
      ctx.beginPath(); ctx.moveTo(px - 4, py - 4); ctx.lineTo(px + 4, py + 4); ctx.moveTo(px - 4, py + 4); ctx.lineTo(px + 4, py - 4); ctx.stroke();
    });
  }

  function drawObsPoints() {
    ctx.fillStyle = 'rgba(60,60,60,0.35)';
    NODES.forEach(function (n) {
      if (!on(n)) return;
      n.obs.forEach(function (row) { ctx.fillRect(sx(row[2]) - 1, sy(row[4]) - 1, 2, 2); });
    });
  }

  function drawFov() {
    if (!TL.p.length) return;
    var k = tlAt(S.t);
    if (k < 0) return;
    var p = TL.p[k], f = TL.f[k], fx_ = f[0], fz = f[2], len = Math.hypot(fx_, fz);
    if (len < 1e-6) return;
    fx_ /= len; fz /= len;
    var th = S.fov * Math.PI / 360;
    var R = Math.max(3, 0.3 * Math.max(W, H) / S.view.k), cxp = sx(p[0]), czp = sy(p[2]), i, a;
    ctx.beginPath(); ctx.moveTo(cxp, czp);
    for (i = 0; i <= 16; i++) { a = -th + 2 * th * i / 16; ctx.lineTo(sx(p[0] + R * (fx_ * Math.cos(a) - fz * Math.sin(a))), sy(p[2] + R * (fx_ * Math.sin(a) + fz * Math.cos(a)))); }
    ctx.closePath();
    ctx.fillStyle = 'rgba(0,0,0,0.06)'; ctx.fill();
    ctx.setLineDash([3, 3]); ctx.strokeStyle = 'rgba(0,0,0,0.4)'; ctx.lineWidth = 1; ctx.stroke(); ctx.setLineDash([]);
    // camera body: a small triangle pointing along the optical axis
    var ux = fx_, uy = -fz;        // forward on screen (unit vector)
    var vx_ = -uy, vy = ux;        // perpendicular on screen
    ctx.fillStyle = '#111';
    ctx.beginPath(); ctx.moveTo(cxp + ux * 10, czp + uy * 10); ctx.lineTo(cxp - ux * 6 + vx_ * 6, czp - uy * 6 + vy * 6); ctx.lineTo(cxp - ux * 6 - vx_ * 6, czp - uy * 6 - vy * 6); ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#111'; ctx.font = 'bold 9px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText('cam', cxp - ux * 14, czp - uy * 14);  // behind the camera body
  }

  function drawNodes() {
    NODES.forEach(function (n, i) {
      if (!on(n)) return;
      var px = sx(n.p[0]), py = sy(n.p[2]), r = rad(n);
      if (px < -20 || py < -20 || px > W + 20 || py > H + 20) return;
      ctx.globalAlpha = dimmed(i) ? 0.15 : 1;
      ctx.fillStyle = nodeColor(i);
      ctx.beginPath(); ctx.arc(px, py, r, 0, 6.2832); ctx.fill();
      ctx.lineWidth = i === S.hov || i === S.sel ? 1.8 : 0.7;
      ctx.strokeStyle = 'rgba(0,0,0,0.65)'; ctx.stroke();
      if (i === S.sel) { ctx.lineWidth = 1.5; ctx.strokeStyle = '#111'; ctx.beginPath(); ctx.arc(px, py, r + 4, 0, 6.2832); ctx.stroke(); }
      ctx.globalAlpha = 1;
    });
  }

  function drawLabel(i, bold) {
    var n = NODES[i], x = sx(n.p[0]), y = sy(n.p[2]), r = rad(n);
    ctx.font = (bold ? 'bold ' : '') + '11px sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
    ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(255,255,255,0.9)';
    var txt = n.label + ' #' + i;
    ctx.strokeText(txt, x + r + 2, y - r); ctx.fillStyle = '#111'; ctx.fillText(txt, x + r + 2, y - r);
  }

  function drawLabels() {
    var visible = 0, i, n;
    for (i = 0; i < NODES.length; i++) if (on(NODES[i])) visible++;
    for (i = 0; i < NODES.length; i++) {
      n = NODES[i];
      if (!on(n) || dimmed(i)) continue;
      if (S.layers.labels && (visible <= 600 || n.n >= 3)) drawLabel(i, false);
    }
    if (S.hov >= 0 && on(NODES[S.hov])) drawLabel(S.hov, true);
    if (S.sel >= 0 && on(NODES[S.sel])) drawLabel(S.sel, true);
  }

  function draw() {
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
    drawGrid();
    if (S.layers.places) drawPlaces();
    if (S.layers.edges) drawEdges();
    if (S.sel >= 0) drawRays(S.sel);
    if (S.layers.obs) drawObsPoints();
    drawFov();
    if (S.layers.nodes) drawNodes();
    if (S.layers.traj) drawTrajectory();  // above the nodes: a thin line stays readable in dense areas
    drawLabels();
  }

  function pick(mx, my) {
    var best = -1, bd = 100, i, n, dx, dy, d;
    for (i = 0; i < NODES.length; i++) {
      n = NODES[i]; if (!on(n)) continue;
      dx = sx(n.p[0]) - mx; dy = sy(n.p[2]) - my; d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = i; }
    }
    return best;
  }

  // ---------- map interaction ----------
  var drag = null;
  cv.addEventListener('mousedown', function (e) { if (e.button === 0) drag = { x: e.clientX, y: e.clientY, cx: S.view.cx, cz: S.view.cz, moved: false }; });
  window.addEventListener('mousemove', function (e) {
    if (drag) {
      var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
      if (drag.moved) { S.view.cx = drag.cx - dx / S.view.k; S.view.cz = drag.cz + dy / S.view.k; draw(); }
      return;
    }
    if (S.tab !== 'map') return;
    var r = cv.getBoundingClientRect(), i = pick(e.clientX - r.left, e.clientY - r.top);
    if (i !== S.hov) { S.hov = i; draw(); }
    var tip = $('tip');
    if (i < 0) { tip.style.display = 'none'; return; }
    var n = NODES[i];
    tip.innerHTML = '<b>' + esc(n.label) + '</b> #' + i + ' · ' + esc(n.id) + '<br>' + n.n + ' observation' + (n.n === 1 ? '' : 's') +
      ' · ' + sec(n.first) + (n.n > 1 ? ' – ' + sec(n.last) : '') + '<br>p_world = (' + n.p.map(function (v) { return num(v); }).join(', ') + ') m' +
      (n.dy === null ? '' : '<br>' + num(Math.abs(n.dy)) + ' m ' + (n.dy > 0 ? 'below' : 'above') + ' camera');
    tip.style.display = 'block';
    tip.style.left = Math.min(e.clientX + 14, window.innerWidth - 330) + 'px';
    tip.style.top = (e.clientY + 14) + 'px';
  });
  window.addEventListener('mouseup', function (e) {
    if (!drag) return;
    var wasDrag = drag.moved; drag = null;
    if (wasDrag || S.tab !== 'map') return;
    var r = cv.getBoundingClientRect();
    select(pick(e.clientX - r.left, e.clientY - r.top));
  });
  cv.addEventListener('mouseleave', function () { if (S.hov !== -1) { S.hov = -1; draw(); } $('tip').style.display = 'none'; });
  cv.addEventListener('wheel', function (e) {
    e.preventDefault();
    var r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    var wxp = wx(mx), wzp = wz(my), f = Math.exp(-e.deltaY * 0.0015);
    S.view.k = clamp(S.view.k * f, 0.3, 3000);
    S.view.cx = wxp - (mx - W / 2) / S.view.k; S.view.cz = wzp + (my - H / 2) / S.view.k;
    draw();
  }, { passive: false });
  cv.addEventListener('dblclick', function (e) { fitView(e.shiftKey); draw(); });
  window.addEventListener('resize', function () { if (S.tab === 'map') { resizeMap(); draw(); } });

  // ---------- selection / detail panel ----------
  function nref(i) { return '<a class="nref" href="#" data-node="' + i + '" style="border-color:' + NODES[i].color + '">#' + i + ' ' + esc(NODES[i].label) + '</a>'; }

  function select(i) {
    S.sel = i;
    renderDetail();
    if (S.tab === 'map') draw(); else if (S.tab === 'labels') { renderLabels.done = false; renderLabels(); }
  }

  function firstCrop(i) {
    var n = NODES[i], k;
    for (k = 0; k < n.obs.length; k++) if (n.obs[k][15]) return n.obs[k][15];
    for (k = 0; k < n.kfs.length; k++) if (FR[n.kfs[k]] && FR[n.kfs[k]].ctx) return FR[n.kfs[k]].ctx;
    return null;
  }

  function legendHtml() {
    var h = '<div class="legend"><h3>Labels <span class="muted">(nodes / observations)</span></h3>';
    D.labels.slice(0, 40).forEach(function (L) {
      h += '<div class="lg"><span class="swatch" style="background:' + L.color + '"></span><a href="#" data-filter="' + esc(L.label) + '">' + esc(L.label) + '</a><span class="muted">' + L.nodes + ' / ' + L.obs + '</span></div>';
    });
    if (D.labels.length > 40) h += '<div class="muted">… ' + (D.labels.length - 40) + ' more</div>';
    h += '<p class="muted" style="margin-top:8px">World frame = camera of frame 0: X right, Z forward (up on the map), Y down. ' +
      'The FOV wedge uses the assumed horizontal FOV set below (the graph stores no intrinsics). Click a label above to highlight its nodes.</p></div>';
    return h;
  }

  function matchesHtml() {
    if (S.match === null) return '';
    var ids = [], i;
    for (i = 0; i < NODES.length; i++) if (S.match.has(i)) ids.push(i);
    var h = '<div class="matches"><h3>Matches for “' + esc(S.q) + '” <span class="muted">' + ids.length + '</span></h3>';
    h += ids.slice(0, 300).map(nref).join('') + (ids.length > 300 ? '<div class="muted">… ' + (ids.length - 300) + ' more</div>' : '') + '</div>';
    return h;
  }

  function renderDetail() {
    var el = $('detail'), i = S.sel, n, place, h = '', k, row;
    if (i < 0) {
      el.innerHTML = '<div class="muted" style="margin-bottom:10px">Click a node on the map, a thumbnail or a check item to inspect it.</div>' + legendHtml() + matchesHtml();
      return;
    }
    n = NODES[i];
    place = n.place ? placeById[n.place] : null;
    h = '<div class="dhead"><span class="swatch" style="background:' + n.color + ';width:12px;height:12px"></span><b>' + esc(n.label) + '</b><span class="muted">' + esc(n.id) + '</span>' +
      '<span class="grow"></span><button class="mini" id="btnZoom">zoom</button><button class="mini" id="btnClear">clear</button></div>';
    h += '<table class="kv">' +
      '<tr><td>observations</td><td>' + n.n + (n.tracks.length ? ' · ' + n.tracks.length + ' track id' + (n.tracks.length === 1 ? '' : 's') : '') + '</td></tr>' +
      '<tr><td>first / last seen</td><td>' + sec(n.first) + ' / ' + sec(n.last) + '</td></tr>' +
      '<tr><td>anchor x, y, z</td><td>' + n.p.map(function (v) { return num(v); }).join(', ') + ' m</td></tr>' +
      '<tr><td>spread around anchor</td><td>' + num(n.spread) + ' m</td></tr>' +
      '<tr><td>height vs camera</td><td>' + (n.dy === null ? '–' : num(Math.abs(n.dy)) + ' m ' + (n.dy > 0 ? 'below' : 'above')) + '</td></tr>' +
      '<tr><td>place</td><td>' + (place ? esc(place.id) + ' · “' + esc(place.label) + '” · ' + place.m.length + ' nodes' : '–') + '</td></tr>' +
      '<tr><td>colour attribute</td><td>' + esc(n.attrs.color || '–') + '</td></tr>' +
      '</table>';
    h += '<div class="crops">';
    var anyCrop = false;
    for (k = 0; k < n.obs.length; k++) {
      row = n.obs[k];
      if (!row[15]) continue;
      anyCrop = true;
      h += '<figure data-frame="' + row[14] + '" title="open frame"><img loading="lazy" src="' + row[15] + '"><figcaption>f' + row[1] + ' · z ' + num(row[7]) + ' m</figcaption></figure>';
    }
    h += '</div>';
    if (n.kfs.length) {
      h += '<div class="muted">keyframes: ' + n.kfs.map(function (fi) { return FR[fi] ? '<a href="#" data-frame="' + fi + '">frame ' + FR[fi].fi + '</a>' : ''; }).join(' · ') + '</div>';
    }
    h += '<table class="tbl"><tr><th>frame</th><th>t</th><th>z</th><th>x</th><th>y</th><th>conf</th><th>track</th></tr>';
    for (k = 0; k < n.obs.length && k < 60; k++) {
      row = n.obs[k];
      h += '<tr><td>' + row[1] + '</td><td>' + num(row[0], 1) + '</td><td>' + num(row[7]) + '</td><td>' + num(row[5]) + '</td><td>' + num(row[6]) + '</td><td>' + num(row[8]) + '</td><td>' + esc(n.tracks.length > 1 ? '?' : (n.tracks[0] || '–')) + '</td></tr>';
    }
    h += '</table>';
    if (!anyCrop) h += '<div class="muted">No crops embedded (run without --no-images next to the keyframes).</div>';
    h += '<details><summary>raw node JSON</summary><pre>' + esc(JSON.stringify(n.raw, null, 1)) + '</pre></details>';
    el.innerHTML = h;
    $('btnZoom').onclick = function () { S.view.cx = n.p[0]; S.view.cz = n.p[2]; S.view.k = Math.max(S.view.k, 40); setTab('map'); };
    $('btnClear').onclick = function () { select(-1); };
  }

  // ---------- labels gallery ----------
  function renderLabels() {
    if (renderLabels.done) return;
    var h = '';
    D.labels.forEach(function (L) {
      h += '<div class="label-group"><h2><span class="swatch" style="background:' + L.color + '"></span>' + esc(L.label) +
        ' <span class="muted">' + L.nodes + ' nodes · ' + L.obs + ' obs · ' + L.singletons + ' singleton' + (L.singletons === 1 ? '' : 's') + '</span></h2><div class="grid">';
      L.idx.forEach(function (i) {
        var src = firstCrop(i);
        h += '<div class="card' + (i === S.sel ? ' sel' : '') + '" data-node="' + i + '" style="border-color:' + NODES[i].color + '">' +
          (src ? '<img loading="lazy" src="' + src + '">' : '<div class="noimg" style="height:80px;display:flex;align-items:center;justify-content:center">no image</div>') +
          '<div class="cap">#' + i + ' · ' + NODES[i].n + ' obs · t=' + num(NODES[i].first, 0) + ' s</div></div>';
      });
      h += '</div></div>';
    });
    $('labels').innerHTML = h;
    renderLabels.done = true;
  }
  renderLabels.done = false;

  // ---------- frames ----------
  function buildFilmstrip() {
    var h = '';
    FR.forEach(function (f, k) {
      h += '<div class="thumb" data-frame="' + k + '" title="frame ' + f.fi + ' · ' + f.n + ' detections">' +
        (f.thumb ? '<img loading="lazy" src="' + f.thumb + '">' : '<span>' + f.fi + '</span>') + '</div>';
    });
    $('filmstrip').innerHTML = h;
  }

  function renderFrame() {
    var f = FR[S.framePos];
    if (!f) { $('frameCap').textContent = 'No keyframes.'; return; }
    var img = $('frameImg'), hot = $('frameHot');
    img.style.display = f.ctx ? '' : 'none';
    if (f.ctx) img.src = f.ctx;
    hot.innerHTML = '';
    if (!f.ctx) hot.innerHTML = '<div class="noimg" style="width:480px;height:270px;display:flex;align-items:center;justify-content:center;text-align:center">keyframe not found<br>' + esc(f.path) + '</div>';
    f.dets.forEach(function (d) {
      var div = document.createElement('div');
      div.className = 'hot';
      div.style.left = (d[2] * 100) + '%'; div.style.top = (d[3] * 100) + '%';
      div.style.width = ((d[4] - d[2]) * 100) + '%'; div.style.height = ((d[5] - d[3]) * 100) + '%';
      div.style.borderColor = NODES[d[0]].color; div.dataset.node = d[0];
      div.title = NODES[d[0]].label + ' #' + d[0];
      hot.appendChild(div);
    });
    // Where does the *stored* p_cam land when projected with the builder's own
    // intrinsics (graph.metadata.geometry)? Consistent geometry puts the ×
    // inside its own box. Older graphs store no intrinsics: fall back to a
    // centred camera with the assumed FOV.
    var IW = D.meta.image_w, IH = D.meta.image_h, svg = $('frameSvg'), parts = '', geo = D.meta.geometry || {}, usedK = false;
    svg.setAttribute('viewBox', '0 0 ' + IW + ' ' + IH);
    if ($('reproj').checked) {
      var fpx = (IW / 2) / Math.tan(S.fov * Math.PI / 360);
      var K = geo[String(f.ch)];
      f.dets.forEach(function (d) {
        var row = NODES[d[0]].obs[d[1]], col = NODES[d[0]].color;
        if (row[5] === null || row[6] === null || !(row[7] > 0)) return;
        var u, v;
        if (K && K.intrinsics_image_px) {
          usedK = true;
          u = K.intrinsics_image_px[0][0] * row[5] / row[7] + K.intrinsics_image_px[0][2];
          v = K.intrinsics_image_px[1][1] * row[6] / row[7] + K.intrinsics_image_px[1][2];
        } else {
          u = IW / 2 + fpx * row[5] / row[7]; v = IH / 2 + fpx * row[6] / row[7];
        }
        // Markers that fall off the image are pinned to its border with the overshoot annotated.
        var cu = clamp(u, 30, IW - 30), cv_ = clamp(v, 30, IH - 30);
        var off = u > IW ? '→ ' + ((u - IW) / IW).toFixed(1) + ' W' : u < 0 ? '← ' + (-u / IW).toFixed(1) + ' W' :
                  v > IH ? '↓ ' + ((v - IH) / IH).toFixed(1) + ' H' : v < 0 ? '↑ ' + (-v / IH).toFixed(1) + ' H' : '';
        parts += '<line x1="' + ((d[2] + d[4]) / 2 * IW) + '" y1="' + ((d[3] + d[5]) / 2 * IH) + '" x2="' + cu + '" y2="' + cv_ + '" stroke="' + col + '" stroke-width="4" stroke-dasharray="14 10"/>' +
          '<circle cx="' + cu + '" cy="' + cv_ + '" r="20" fill="none" stroke="' + col + '" stroke-width="7"/>' +
          '<path d="M' + (cu - 13) + ' ' + (cv_ - 13) + 'L' + (cu + 13) + ' ' + (cv_ + 13) + 'M' + (cu - 13) + ' ' + (cv_ + 13) + 'L' + (cu + 13) + ' ' + (cv_ - 13) + '" stroke="' + col + '" stroke-width="7"/>';
        if (off) parts += '<text x="' + (u > IW ? cu - 28 : cu + 28) + '" y="' + (cv_ - 24) + '" font-size="40" font-weight="bold" fill="' + col +
          '" stroke="#fff" stroke-width="8" paint-order="stroke" text-anchor="' + (u > IW ? 'end' : 'start') + '">' + off + ' off-image</text>';
      });
    }
    svg.innerHTML = parts;
    $('frameCap').innerHTML = '<b>frame ' + f.fi + '</b> · t = ' + sec(f.t) + (f.ch === null ? '' : ' · chunk ' + f.ch) +
      ' · ' + f.dets.length + ' detection' + (f.dets.length === 1 ? '' : 's') + (f.scene ? ' · scene: ' + esc(f.scene) : '') +
      (parts ? '<br><span class="muted">⊗ = where the stored p_cam reprojects with ' + (usedK ? 'the builder’s intrinsics' : 'a centred ' + S.fov + '° camera') + ' — it should sit inside its own box</span>' : '') +
      '<br><span class="muted">' + esc(f.path) + '</span>';
    $('fPos').textContent = (S.framePos + 1) + ' / ' + FR.length;
    Array.prototype.forEach.call($('filmstrip').children, function (c, k) {
      c.classList.toggle('on', k === S.framePos);
      if (k === S.framePos) c.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    });
  }

  // ---------- checks ----------
  function drawPlot(canvas, p) {
    var c = canvas.getContext('2d'), w = canvas.width, h = canvas.height, L = 44, R = 12, T = 10, B = 30;
    var xl = p.xlim, yl = p.ylim;
    function X(x) { return L + (x - xl[0]) / (xl[1] - xl[0]) * (w - L - R); }
    function Y(y) { return h - B - (y - yl[0]) / (yl[1] - yl[0]) * (h - T - B); }
    c.clearRect(0, 0, w, h);
    c.fillStyle = '#fff'; c.fillRect(0, 0, w, h);
    c.strokeStyle = '#e6e9ed'; c.lineWidth = 1;
    [-60, -30, 30, 60].forEach(function (y) { c.beginPath(); c.moveTo(L, Y(y) + 0.5); c.lineTo(w - R, Y(y) + 0.5); c.stroke(); });
    c.strokeStyle = '#555'; c.beginPath(); c.moveTo(L, Y(0) + 0.5); c.lineTo(w - R, Y(0) + 0.5); c.stroke();
    if (p.vline !== undefined && p.vline !== null) {
      c.setLineDash([4, 3]); c.strokeStyle = '#2c7bb6'; c.beginPath(); c.moveTo(X(p.vline) + 0.5, T); c.lineTo(X(p.vline) + 0.5, h - B); c.stroke(); c.setLineDash([]);
    }
    c.fillStyle = 'rgba(31,119,180,0.35)';
    p.points.forEach(function (q) { c.beginPath(); c.arc(X(q[0]), Y(q[1]), 1.8, 0, 6.2832); c.fill(); });
    if (p.line && p.line.length > 1) {
      c.strokeStyle = '#c62828'; c.lineWidth = 2; c.beginPath();
      p.line.forEach(function (q, k) { k ? c.lineTo(X(q[0]), Y(q[1])) : c.moveTo(X(q[0]), Y(q[1])); });
      c.stroke();
    }
    c.fillStyle = '#444'; c.font = '11px sans-serif'; c.textAlign = 'center'; c.textBaseline = 'top';
    [0, 0.25, 0.5, 0.75, 1].forEach(function (x) { c.fillText(String(x), X(x), h - B + 5); });
    c.textAlign = 'right'; c.textBaseline = 'middle';
    [-90, -45, 0, 45, 90].forEach(function (y) { c.fillText(y + '°', L - 5, Y(y)); });
    c.textAlign = 'center'; c.textBaseline = 'bottom'; c.font = '11px sans-serif'; c.fillStyle = '#222';
    c.fillText(p.xlabel, (L + w - R) / 2, h - 2);
    c.save(); c.translate(11, (T + h - B) / 2); c.rotate(-Math.PI / 2); c.textAlign = 'center'; c.textBaseline = 'top'; c.fillText(p.ylabel, 0, 0); c.restore();
    if (p.legend) {  // bottom-right (the empty corner of the bearing plot), one row per entry
      var lx = w - R - 6, ly = h - B - 8 - 14 * (p.legend.length - 1), li, tw;
      c.font = '10px sans-serif'; c.textBaseline = 'middle';
      for (li = p.legend.length - 1; li >= 0; li--) {
        c.textAlign = 'right'; c.fillStyle = '#333'; c.fillText(p.legend[li], lx, ly);
        tw = c.measureText(p.legend[li]).width;
        c.beginPath();
        if (li === 0) { c.fillStyle = 'rgba(31,119,180,0.7)'; c.arc(lx - tw - 8, ly, 3, 0, 6.2832); c.fill(); }
        if (li === 1) { c.strokeStyle = '#c62828'; c.lineWidth = 2; c.moveTo(lx - tw - 14, ly); c.lineTo(lx - tw - 3, ly); c.stroke(); }
        if (li === 2) { c.setLineDash([3, 2]); c.strokeStyle = '#2c7bb6'; c.lineWidth = 2; c.moveTo(lx - tw - 9, ly - 5); c.lineTo(lx - tw - 9, ly + 5); c.stroke(); c.setLineDash([]); }
        ly += 14;
      }
    }
  }

  function itemHtml(it) {
    return '<div class="item"><span class="refs">' + (it.nodes || []).map(nref).join('') + '</span>' + esc(it.text) + '</div>';
  }

  function renderChecks() {
    if (renderChecks.done) return;
    var h = '';
    D.checks.forEach(function (ch, ci) {
      h += '<div class="check ' + ch.status + '"><div class="check-head"><span class="dot"></span><b>' + esc(ch.title) + '</b><span class="sum">' + esc(ch.summary) + '</span></div>';
      h += '<div class="check-body">';
      if (ch.plot) h += '<canvas class="plot" data-plot="' + ci + '" width="460" height="250"></canvas>';
      if (ch.lines && ch.lines.length) h += '<ul class="lines">' + ch.lines.map(function (l) { return '<li>' + esc(l) + '</li>'; }).join('') + '</ul>';
      if (ch.table) {
        h += '<table class="tbl"><tr>' + ch.table.cols.map(function (c) { return '<th>' + esc(c) + '</th>'; }).join('') + '</tr>';
        ch.table.rows.forEach(function (r, ri) {
          h += '<tr>' + r.map(function (c, cj) {
            var cell = esc(c);
            if (cj === 0 && ch.table.colors) cell = '<span class="cell-label"><i style="background:' + ch.table.colors[ri] + '"></i>' + cell + '</span>';
            return '<td>' + cell + '</td>';
          }).join('') + '</tr>';
        });
        h += '</table>';
      }
      if (ch.items && ch.items.length) h += '<div class="items">' + ch.items.map(itemHtml).join('') + '</div>';
      h += '</div></div>';
    });
    $('checks').innerHTML = h;
    Array.prototype.forEach.call(document.querySelectorAll('canvas[data-plot]'), function (c) { drawPlot(c, D.checks[+c.dataset.plot].plot); });
    renderChecks.done = true;
  }
  renderChecks.done = false;

  // ---------- header / tabs / footer ----------
  function buildHeader() {
    var m = D.meta, cc = {}, k;
    D.checks.forEach(function (ch) { cc[ch.status] = (cc[ch.status] || 0) + 1; });
    $('title').textContent = 'DirectMe scene graph · ' + (m.scene_id || 'graph');
    function chip(text, cls) { return '<span class="chip' + (cls ? ' ' + cls : '') + '">' + text + '</span>'; }
    $('chips').innerHTML =
      chip('<b>' + m.n_nodes + '</b> nodes') + chip('<b>' + m.n_obs + '</b> observations') +
      chip('<b>' + m.singletons + '</b> singletons', m.n_nodes && m.singletons / m.n_nodes > 0.5 ? 'warn' : '') +
      chip('<b>' + m.n_labels + '</b> labels') + chip('<b>' + m.n_places + '</b> places') +
      chip('<b>' + m.n_timeline + '</b> poses · ' + num(m.duration_s, 0) + ' s · ' + num(m.path_m, 1) + ' m') +
      chip('<b>' + m.n_frames + '</b> keyframes' + (m.n_frames_missing ? ' · ' + m.n_frames_missing + ' missing' : ''), m.n_frames_missing ? 'warn' : '') +
      (cc.fail ? chip('<b>' + cc.fail + '</b> check' + (cc.fail === 1 ? '' : 's') + ' failed', 'fail') : '') +
      (cc.warn ? chip('<b>' + cc.warn + '</b> warning' + (cc.warn === 1 ? '' : 's'), 'warn') : '');
    var tabs = [['map', 'Map'], ['labels', 'Labels (' + m.n_labels + ')'], ['frames', 'Frames (' + m.n_frames + ')'], ['check', 'Checks']];
    $('tabs').innerHTML = tabs.map(function (t) {
      var extra = t[0] === 'check' && (cc.fail || cc.warn) ? ' <span class="bad">' + (cc.fail ? cc.fail + ' failed' : '') + (cc.fail && cc.warn ? ', ' : '') + '<span class="wrn">' + (cc.warn ? cc.warn + ' warn' : '') + '</span></span>' : '';
      return '<div class="tab' + (S.tab === t[0] ? ' active' : '') + '" data-tab="' + t[0] + '">' + t[1] + extra + '</div>';
    }).join('');
  }

  function setTab(name) {
    S.tab = name;
    Array.prototype.forEach.call($('tabs').children, function (c) { c.classList.toggle('active', c.dataset.tab === name); });
    ['map', 'labels', 'frames', 'check'].forEach(function (v) { $('view-' + v).classList.toggle('active', v === name); });
    if (name === 'map') { resizeMap(); draw(); }
    if (name === 'labels') renderLabels();
    if (name === 'frames') renderFrame();
    if (name === 'check') renderChecks();
  }

  function buildFooter() {
    $('controls').innerHTML =
      '<button class="btn" id="play">▶ play</button>' +
      '<label>t <input type="range" id="tRange" min="0" max="' + T_MAX + '" step="0.05" value="' + T_MAX + '"> <span id="tLabel"></span></label>' +
      '<label>FOV <input type="range" id="fov" min="20" max="150" step="5" value="' + S.fov + '"> <span id="fovLabel">' + S.fov + '°</span></label>' +
      '<label>colour <select id="colorBy"><option value="label">label</option><option value="time">first seen</option><option value="height">height vs camera</option><option value="obs">#observations</option></select></label>' +
      '<span class="layers">' + [['traj', 'trajectory'], ['nodes', 'nodes'], ['obs', 'all observations'], ['edges', 'near edges'], ['places', 'places'], ['labels', 'labels']].map(function (l) {
        return '<label><input type="checkbox" data-layer="' + l[0] + '"' + (S.layers[l[0]] ? ' checked' : '') + '>' + l[1] + '</label>';
      }).join('') + '</span>';
    $('tRange').oninput = function () { S.t = +this.value; updateTime(); draw(); };
    $('fov').oninput = function () { S.fov = +this.value; $('fovLabel').textContent = S.fov + '°'; draw(); if (S.tab === 'frames') renderFrame(); };
    $('reproj').onchange = function () { renderFrame(); };
    $('colorBy').onchange = function () { S.colorBy = this.value; draw(); };
    Array.prototype.forEach.call(document.querySelectorAll('[data-layer]'), function (c) {
      c.onchange = function () { S.layers[this.dataset.layer] = this.checked; draw(); };
    });
    $('play').onclick = function () {
      S.playing = !S.playing;
      this.textContent = S.playing ? '❚❚ pause' : '▶ play';
      if (S.playing) { if (S.t >= T_MAX) S.t = 0; lastTs = 0; requestAnimationFrame(tick); }
    };
    updateTime();
  }

  var lastTs = 0;
  function tick(ts) {
    if (!S.playing) return;
    if (!lastTs) lastTs = ts;
    S.t = Math.min(T_MAX, S.t + (ts - lastTs) / 1000 * 8);
    lastTs = ts;
    $('tRange').value = S.t; updateTime(); draw();
    if (S.t >= T_MAX) { S.playing = false; $('play').textContent = '▶ play'; lastTs = 0; return; }
    requestAnimationFrame(tick);
  }

  function updateTime() {
    var k = tlAt(S.t), shown = 0, i;
    for (i = 0; i < NODES.length; i++) if (on(NODES[i])) shown++;
    $('tLabel').textContent = 't = ' + sec(S.t) + ' / ' + sec(T_MAX) + (k >= 0 ? ' · frame ' + TL.fi[k] + ' · chunk ' + TL.ch[k] : '') + ' · ' + shown + ' nodes';
  }

  // ---------- global events ----------
  document.addEventListener('click', function (e) {
    var el = e.target.closest('[data-node]');
    if (el) { e.preventDefault(); select(+el.dataset.node); return; }
    el = e.target.closest('[data-tab]');
    if (el) { setTab(el.dataset.tab); return; }
    el = e.target.closest('[data-frame]');
    if (el) { e.preventDefault(); S.framePos = +el.dataset.frame; setTab('frames'); return; }
    el = e.target.closest('[data-filter]');
    if (el) { e.preventDefault(); $('search').value = el.dataset.filter; applySearch(); return; }
    el = e.target.closest('.check-head');
    if (el) { var body = el.nextElementSibling; body.style.display = body.style.display === 'none' ? '' : 'none'; }
  });

  $('search').addEventListener('input', function () { applySearch(); });
  function applySearch() {
    S.q = $('search').value.trim().toLowerCase();
    S.match = S.q ? new Set(NODES.map(function (n, i) { return n.label.toLowerCase().indexOf(S.q) >= 0 ? i : -1; }).filter(function (i) { return i >= 0; })) : null;
    if (S.sel < 0) renderDetail();
    draw();
  }

  document.addEventListener('keydown', function (e) {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (e.key === 'Escape') { select(-1); }
    if (S.tab === 'frames' && e.key === 'ArrowLeft') { S.framePos = Math.max(0, S.framePos - 1); renderFrame(); }
    if (S.tab === 'frames' && e.key === 'ArrowRight') { S.framePos = Math.min(FR.length - 1, S.framePos + 1); renderFrame(); }
  });
  $('fPrev').onclick = function () { S.framePos = Math.max(0, S.framePos - 1); renderFrame(); };
  $('fNext').onclick = function () { S.framePos = Math.min(FR.length - 1, S.framePos + 1); renderFrame(); };

  // ---------- boot ----------
  buildHeader(); buildFooter(); buildFilmstrip();
  resizeMap(); fitView(); draw(); renderDetail();
  if (!TL.p.length) { var mh = document.querySelector('.map-help'); if (mh) mh.textContent = 'no ego_pose_timeline: camera path / FOV wedge unavailable'; }
})();
</script>
</body>
</html>
"""


def render_html(s: GraphSummary) -> str:
    """Render the inspector page for ``s`` (call :func:`embed_images` first for thumbnails)."""
    payload = {k: getattr(s, k) for k in ("meta", "nodes", "tl", "places", "frames", "edges", "labels", "checks")}
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    title = f"DirectMe scene graph · {s.meta['scene_id'] or 'graph'}"
    return _HTML.replace("__TITLE__", html.escape(title)).replace("__DATA_JSON__", blob)


# ---------------------------------------------------------------------------
# Static PNG overview
# ---------------------------------------------------------------------------
def render_overview_png(s: GraphSummary, out_path: str | Path, dpi: int = 130) -> Path:
    """Save a static overview (map · label counts · observations-per-node histogram)."""
    import matplotlib
    if not os.environ.get("DISPLAY"):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    m = s.meta
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(18, 6.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.0, 1.0, 1.0], wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    P = np.asarray(s.tl["p"], dtype=float).reshape(-1, 3)
    if len(P) > 1:
        segs = np.stack([P[:-1, [0, 2]], P[1:, [0, 2]]], axis=1)
        t = np.asarray(s.tl["t"], dtype=float)
        ax.add_collection(LineCollection(segs, cmap="turbo", array=(t[:-1] + t[1:]) / 2, linewidth=2.4, zorder=6))
        for p_, name, col in ((P[0], "start", "#2ca02c"), (P[-1], "end", "#d62728")):
            ax.plot(p_[0], p_[2], "o", color=col, ms=8, zorder=7)
            ax.annotate(name, (p_[0], p_[2]), xytext=(5, 5), textcoords="offset points", fontsize=9, color=col)
    for L in s.labels:
        idx = L["idx"]
        if not idx:
            continue
        pts = s.anchor[idx]
        ax.scatter(pts[:, 0], pts[:, 2], s=16 + 6 * np.sqrt(s.obs_count[idx]), c=L["color"],
                   edgecolors="black", linewidths=0.5, alpha=0.8, zorder=4)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    # Frame the bulk of the graph: the ego path plus the 5–95% box of the node
    # anchors, so a few far-flung outliers do not squash everything.
    xlo, xhi, zlo, zhi = np.inf, -np.inf, np.inf, -np.inf
    if len(P):
        xlo, xhi, zlo, zhi = P[:, 0].min(), P[:, 0].max(), P[:, 2].min(), P[:, 2].max()
    if len(s.anchor):
        qx0, qx1 = np.percentile(s.anchor[:, 0], [5, 95])
        qz0, qz1 = np.percentile(s.anchor[:, 2], [5, 95])
        w, h = max(qx1 - qx0, 2.0), max(qz1 - qz0, 2.0)
        cx_, cz_ = (qx0 + qx1) / 2, (qz0 + qz1) / 2
        xlo, xhi = min(xlo, cx_ - 0.65 * w), max(xhi, cx_ + 0.65 * w)
        zlo, zhi = min(zlo, cz_ - 0.65 * h), max(zhi, cz_ + 0.65 * h)
    if not np.isfinite(xlo):
        xlo = xhi = zlo = zhi = 0.0
    ax.set_xlim(min(xlo, xhi) - 1, max(xlo, xhi) + 1)
    ax.set_ylim(min(zlo, zhi) - 1, max(zlo, zhi) + 1)
    off = int(np.sum((s.anchor[:, 0] < ax.get_xlim()[0]) | (s.anchor[:, 0] > ax.get_xlim()[1])
                     | (s.anchor[:, 2] < ax.get_ylim()[0]) | (s.anchor[:, 2] > ax.get_ylim()[1])))
    ax.set_xlabel("X (right, m)")
    ax.set_ylabel("Z (forward, m)")
    ax.set_title("Top-down map — camera of frame 0, trajectory coloured by time"
                 + (f"  (+{off} nodes off-range)" if off else ""), fontsize=11)

    ax2 = fig.add_subplot(gs[0, 1])
    top = s.labels[:20][::-1]
    ax2.barh(range(len(top)), [L["nodes"] for L in top], color=[L["color"] for L in top])
    ax2.set_yticks(range(len(top)))
    ax2.set_yticklabels([L["label"] for L in top], fontsize=9)
    for k, L in enumerate(top):
        ax2.text(L["nodes"] + 0.3, k, f"{L['nodes']} / {L['obs']} / {L['singletons']}", va="center", fontsize=8)
    ax2.set_xlabel("nodes / observations / singletons")
    ax2.set_title("Labels (top 20 by node count)", fontsize=11)
    ax2.margins(x=0.32)

    ax3 = fig.add_subplot(gs[0, 2])
    if s.obs_count.size:
        bins = np.arange(0.5, float(s.obs_count.max()) + 1.5, 1.0)
        ax3.hist(s.obs_count, bins=bins, color="#1f77b4")
    ax3.set_yscale("log")
    ax3.set_xlabel("observations per node")
    ax3.set_ylabel("nodes (log)")
    ax3.set_title(f"{m['n_nodes']} nodes, {m['n_obs']} observations, "
                  f"{m['singletons']} singletons ({_pct(m['singletons'], m['n_nodes'])})", fontsize=11)
    ax3.grid(alpha=0.3)

    fig.suptitle(
        f"{m['scene_id'] or 'scene graph'} · {m['n_labels']} labels · {m['n_places']} places · "
        f"{m['n_timeline']} poses · {m['path_m']:.1f} m path", fontsize=12
    )
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Convenience entry points
# ---------------------------------------------------------------------------
def save_scene_report(
    graph: str | Path | dict[str, Any],
    out_dir: str | Path,
    *,
    frames_root: str | Path | None = None,
    images: bool = True,
    png: bool = True,
    context_width: int | None = None,
    crop_size: int | None = None,
    quality: int = 75,
) -> dict[str, Path]:
    """Write ``scene_graph_report.html`` (+ ``overview.png``) for one graph.

    ``graph`` is a path to ``scene_graph.json`` or an already-loaded dict.
    Returns the written paths keyed by ``"html"`` and ``"png"``.
    """
    path = None
    if isinstance(graph, (str, Path)):
        path = Path(graph)
        graph = json.loads(path.read_text(encoding="utf-8"))
    s = summarize_graph(graph, graph_path=path, frames_root=frames_root)
    if images:
        embed_images(s, context_width=context_width, crop_size=crop_size, quality=quality)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    html_path = out / "scene_graph_report.html"
    html_path.write_text(render_html(s), encoding="utf-8")
    written["html"] = html_path
    if png:
        written["png"] = render_overview_png(s, out / "overview.png")
    return written


def summary_row(s: GraphSummary) -> dict[str, Any]:
    """One flat, CSV-friendly row of the key numbers and check outcomes of ``s``."""
    m = s.meta
    mt = s.metrics
    return {
        "scene": m["scene_id"],
        "nodes": m["n_nodes"],
        "observations": m["n_obs"],
        "singletons_pct": _pct(m["singletons"], m["n_nodes"]),
        "labels": m["n_labels"],
        "places": m["n_places"],
        "poses": m["n_timeline"],
        "duration_s": _r(m["duration_s"], 1),
        "path_m": _r(m["path_m"], 1),
        "max_step_m": _r(m["max_step_m"], 2),
        "chunks_rejected": m["drift"].get("n_chunks_rejected", 0),
        "implied_cx_pct": mt.get("implied_cx_pct", ""),
        "implied_cy_pct": mt.get("implied_cy_pct", ""),
        "sign_flip_lr_pct": mt.get("viol_lr_pct", ""),
        "reproj_inside_pct": mt.get("reproj_inside_pct", ""),
        "sign_flip_ud_pct": mt.get("viol_ud_pct", ""),
        "bearing_h_med_deg": mt.get("bearing_h_med_deg", ""),
        "bearing_v_med_deg": mt.get("bearing_v_med_deg", ""),
        "checks_failed": check_counts(s)["fail"],
        "checks_warned": check_counts(s)["warn"],
        "failed_checks": "; ".join(ch["title"] for ch in s.checks if ch["status"] == "fail"),
    }


def _scene_name(graph_path: Path) -> str:
    """``<scene>/scene_graph.json`` or ``<scene>/directme_mapping_run/scene_graph.json`` → scene."""
    parent = graph_path.parent
    return parent.parent.name if parent.name == "directme_mapping_run" else parent.name


def _inspect_one(job: tuple) -> tuple[dict[str, Any], Path | None]:
    """Worker for :func:`summarize_graphs_dir` (module level so it can be pickled)."""
    gp, frames_root, png_path, dpi = job
    scene = _scene_name(gp)
    try:
        s = summarize_graph(json.loads(gp.read_text(encoding="utf-8")), scene_id=scene, graph_path=gp, frames_root=frames_root)
        png = render_overview_png(s, png_path, dpi=dpi)
    except Exception as exc:  # keep the batch going; report the scene as failed
        return {"scene": scene, "failed_checks": f"report failed: {type(exc).__name__}: {exc}"}, None
    row = summary_row(s)
    row["graph_path"] = str(gp)
    return row, png


def _thumb_jpeg_uri(png: Path, width: int = 320) -> str:
    Image, _draw, _font = _pil()
    with Image.open(png) as im:
        small = im.convert("RGB").resize((width, max(1, round(im.height * width / im.width))), Image.BILINEAR)
    return _jpeg_uri(small, 70)


def summarize_graphs_dir(
    graphs_dir: str | Path,
    out_dir: str | Path,
    *,
    frames_root: str | Path | None = None,
    dpi: int = 80,
    workers: int = 1,
) -> dict[str, Path]:
    """Image-free checks over every scene graph in ``graphs_dir``.

    Accepts both ``<scene>/scene_graph.json`` (release layout) and
    ``<scene>/directme_mapping_run/scene_graph.json`` (build layout).
    Writes ``summary.csv`` and ``index.html`` (one thumbnail + one row per
    scene, failed checks first) under ``out_dir``; PNGs go to ``out_dir/png``.
    ``workers > 1`` inspects the graphs in parallel processes.
    """
    graphs_dir, out_dir = Path(graphs_dir), Path(out_dir)
    (out_dir / "png").mkdir(parents=True, exist_ok=True)
    jobs = [
        (gp, frames_root, out_dir / "png" / f"{_scene_name(gp)}.png", dpi)
        for gp in sorted([*graphs_dir.glob("*/scene_graph.json"), *graphs_dir.glob("*/directme_mapping_run/scene_graph.json")])
    ]
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_inspect_one, jobs, chunksize=2))
    else:
        results = [_inspect_one(job) for job in jobs]
    rows = [row for row, _png in results]
    thumbs = {row["scene"]: _thumb_jpeg_uri(png) for row, png in results if png is not None}

    def _sort_key(r: dict[str, Any]) -> tuple:
        return (-(r.get("checks_failed") or 0), -(r.get("checks_warned") or 0), r.get("scene", ""))

    rows.sort(key=_sort_key)
    fields = ["scene", "nodes", "observations", "singletons_pct", "labels", "places", "poses", "duration_s", "path_m",
              "max_step_m", "chunks_rejected", "implied_cx_pct", "implied_cy_pct", "sign_flip_lr_pct", "sign_flip_ud_pct",
              "reproj_inside_pct", "bearing_h_med_deg", "bearing_v_med_deg", "checks_failed", "checks_warned", "failed_checks"]
    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    cols = ["scene", "nodes", "observations", "singletons_pct", "poses", "path_m", "chunks_rejected", "implied_cx_pct",
            "reproj_inside_pct", "sign_flip_lr_pct", "bearing_h_med_deg", "checks_failed", "checks_warned", "failed_checks"]
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>scene graph checks</title>",
        "<style>body{font:13px/1.4 -apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:16px}"
        "table{border-collapse:collapse}th,td{padding:3px 8px;border-bottom:1px solid #e3e6ea;text-align:left;white-space:nowrap}"
        "th{position:sticky;top:0;background:#fff;cursor:pointer}td.fail{color:#c62828;font-weight:600}"
        "img{width:150px;display:block}tr:hover td{background:#f6f9fc}</style></head><body>",
        f"<h2>Scene graph checks — {len(rows)} graphs</h2>",
        "<p>Sorted by failed checks. Thumbnails: top-down map with the ego trajectory. "
        "Click a header to sort; click a thumbnail for the full-size PNG.</p>",
        "<table id='t'><thead><tr>" + "".join(f"<th data-k='{c}'>{c}</th>" for c in cols) + "</tr></thead><tbody>",
    ]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            if c == "scene":
                thumb = thumbs.get(str(v))
                v = (f"<a href='png/{html.escape(str(v))}.png'><img src='{thumb}'></a>" if thumb else "") + html.escape(str(v))
            cells.append(f"<td class='{'fail' if (c == 'checks_failed' and v) else ''}'>{v}</td>")
        parts.append("<tr>" + "".join(cells) + "</tr>")
    parts.append("</tbody></table><script>"
                 "document.querySelectorAll('th').forEach(function(th){th.onclick=function(){"
                 "var k=th.dataset.k,t=document.getElementById('t'),rows=[].slice.call(t.tBodies[0].rows,0);"
                 "rows.sort(function(a,b){var x=a.cells[th.cellIndex].textContent,y=b.cells[th.cellIndex].textContent;"
                 "var nx=parseFloat(x),ny=parseFloat(y);return isNaN(nx)||isNaN(ny)?x.localeCompare(y):nx-ny;});"
                 "rows.forEach(function(r){t.tBodies[0].appendChild(r);});};});</script></body></html>")
    index_path = out_dir / "index.html"
    index_path.write_text("".join(parts), encoding="utf-8")
    return {"csv": csv_path, "index": index_path, "png_dir": out_dir / "png"}
