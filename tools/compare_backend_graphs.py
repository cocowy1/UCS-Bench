#!/usr/bin/env python3
"""Compare scene graphs built by two depth+pose backends on the same videos.

    python tools/compare_backend_graphs.py \\
        --graph_root_a runs/ucsbench_perception_graphs_geomfix --name_a DA3 \\
        --graph_root_b runs/ucsbench_scal3r_graphs --name_b SCAL3R \\
        --uids_file uids.txt --out ucsbench_output/scal3r2026/geometry

Both graph sets come from the same detection, segmentation and tracking, so
everything reported here is a difference in geometry (depth and camera pose)
and in how the poses were stitched. Nothing is re-run: every number is computed
from the stored graphs, per backend and video:

* coverage, nodes and observations;
* ego path length and per-frame step;
* object distance (camera-frame depth of the stored object points), and a
  scale check: the height common classes must have for the stored depth to be
  right (``z * box height / focal length`` against a typical height), which
  says how far a backend is from metric scale;
* static-object stability: spread of a node's world positions over time, and
  how much static structure is fragmented into nodes;
* revisit consistency: when the camera is back within 2 m of an earlier
  position at least 60 s later, how far the same-label object points lie from
  the earlier ones (world-frame drift), against consecutive frames as the
  noise floor;
* chunk / block boundaries: camera step and object-depth jump at the frames
  where one stitched unit ends and the next starts, against the other frames.

For SCAL3R the per-frame block scale is read from ``scal3r_segments.json``
written by ``tools/build_graphs_scal3r.py`` next to the graph.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.chdir(Path(__file__).resolve().parent.parent)
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402

from directme.eval.geometry_diagnostics import STATIC_LABEL_TOKENS  # noqa: E402
from directme.geometry.object_scale import scale_from_objects, units_per_metre  # noqa: E402

REVISIT_RADIUS_M = 2.0
REVISIT_MIN_GAP_S = 60.0
MAX_PAIRS_PER_VIDEO = 300


def _is_static(label: str) -> bool:
    tokens = set(str(label).lower().replace("/", " ").replace("_", " ").split())
    return bool(tokens & STATIC_LABEL_TOKENS)


def stratum(uid: str) -> str:
    if uid.startswith("egolife"):
        return "egolife"
    if uid.startswith("scene"):
        return "scene"
    if re.match(r"^[0-9a-f]{8}-", uid):
        return "uuid"
    if re.match(r"^\d+$", uid):
        return "numeric"
    return "named"


def length_class(n_frames: int) -> str:
    return "short (<300f)" if n_frames < 300 else "medium (300-999f)" if n_frames < 1000 else "long (>=1000f)"


def _same_label_nn(points_a: dict, points_b: list) -> np.ndarray:
    """For every static point in ``points_b``, distance to the nearest same-label point in ``points_a``."""
    out = []
    for label, p in points_b:
        ref = points_a.get(label)
        if ref is not None:
            out.append(float(np.min(np.linalg.norm(ref - p, axis=1))))
    return np.asarray(out) if out else np.zeros(0)


def _pair_score(by_frame: dict, i: int, j: int, min_points: int = 3) -> float | None:
    pts_i = [(o["label"], o["p_world"]) for o in by_frame.get(i, []) if _is_static(o["label"])]
    pts_j = [(o["label"], o["p_world"]) for o in by_frame.get(j, []) if _is_static(o["label"])]
    if len(pts_i) < min_points or len(pts_j) < min_points:
        return None
    ref: dict = {}
    for label, p in pts_i:
        ref.setdefault(label, []).append(p)
    d = _same_label_nn({k: np.asarray(v) for k, v in ref.items()}, pts_j)
    return float(np.median(d)) if d.size >= min_points else None


def graph_metrics(graph_json: Path, n_video_frames: int, block_scales: list | None) -> dict:
    g = json.loads(graph_json.read_text())
    nodes = g["nodes"]
    timeline = g["metadata"].get("ego_pose_timeline", [])
    telemetry = g["metadata"].get("drift_telemetry", {})

    obs = [(n["semantic_label"], o) for n in nodes for o in n["observations"]]
    by_frame: dict = defaultdict(list)
    for _label, o in obs:
        by_frame[int(o["frame_index"])].append(o)

    frames = np.asarray([int(e["frame_index"]) for e in timeline], dtype=int)
    centers = np.asarray([np.asarray(e["T_world_from_camera"])[:3, 3] for e in timeline], dtype=float)
    times = np.asarray([float(e["timestamp"]) for e in timeline], dtype=float)
    chunk_of = np.asarray([int(e.get("chunk_id", 0)) for e in timeline], dtype=int)

    consecutive = np.where(np.diff(frames) == 1)[0]
    steps = np.linalg.norm(centers[consecutive + 1] - centers[consecutive], axis=1)
    at_boundary = chunk_of[consecutive + 1] != chunk_of[consecutive]
    if block_scales is not None and len(block_scales) == n_video_frames:
        sc = np.asarray(block_scales, dtype=float)
        at_boundary = np.abs(sc[frames[consecutive + 1]] - sc[frames[consecutive]]) > 1e-6
    inner = ~at_boundary

    def frame_depth(i: int) -> float | None:
        z = [float(o["p_cam"][2]) for o in by_frame.get(i, [])]
        return float(np.median(z)) if len(z) >= 2 else None

    def depth_jump(idx: np.ndarray) -> list:
        out = []
        for k in idx:
            a, b = frame_depth(int(frames[k])), frame_depth(int(frames[k] + 1))
            if a and b and a > 0 and b > 0:
                out.append(abs(np.log2(b / a)))
        return out

    def pair_scores(idx: np.ndarray, cap: int) -> list:
        if len(idx) > cap:
            idx = idx[np.linspace(0, len(idx) - 1, cap).astype(int)]
        return [s for s in (_pair_score(by_frame, int(frames[k]), int(frames[k] + 1)) for k in idx) if s is not None]

    # How far the backend's unit is from a metre (the height common classes must have for the
    # stored depth to be right). Every length below is also reported divided by it, because a
    # backend whose unit is half a metre must not look twice as consistent.
    geometry = g["metadata"].get("geometry", {})
    focal_y = _median_or_none([float(v["intrinsics_image_px"][1][1]) for v in geometry.values()
                               if isinstance(v, dict) and v.get("intrinsics_image_px")])
    if focal_y:
        per_class = defaultdict(list)
        for label, o in obs:
            box = o.get("bbox_xyxy")
            u = units_per_metre(float(o["p_cam"][2]), max(float(box[3]) - float(box[1]), 1.0), focal_y, label) if box else None
            if u is not None and float(o["p_cam"][2]) < 30:
                per_class[str(label)].append(u)
        scale = scale_from_objects(per_class)
    else:
        scale = {"units_per_metre": None, "classes": {}}
    unit = scale["units_per_metre"] or 1.0  # units of this graph per metre
    revisit_radius = REVISIT_RADIUS_M / unit

    # revisit pairs: camera back within the radius after the minimum gap
    revisit: list = []
    n_rev_pairs = 0
    if len(frames) > 1:
        dist = np.linalg.norm(centers[None, :, :] - centers[:, None, :], axis=2)
        gap = times[None, :] - times[:, None]
        ii, jj = np.where((dist <= revisit_radius) & (gap >= REVISIT_MIN_GAP_S))
        n_rev_pairs = len(ii)
        if len(ii) > MAX_PAIRS_PER_VIDEO:
            keep = np.linspace(0, len(ii) - 1, MAX_PAIRS_PER_VIDEO).astype(int)
            ii, jj = ii[keep], jj[keep]
        for a, b in zip(ii.tolist(), jj.tolist()):
            s = _pair_score(by_frame, int(frames[a]), int(frames[b]))
            if s is not None:
                revisit.append(s)

    z_all = np.asarray([float(o["p_cam"][2]) for _l, o in obs], dtype=float) if obs else np.zeros(0)
    mads = []
    for n in nodes:
        if not _is_static(n["semantic_label"]) or len(n["observations"]) < 3:
            continue
        pts = np.asarray([o["p_world"] for o in n["observations"] if o.get("p_world")], dtype=float)
        if pts.ndim != 2 or len(pts) < 3 or not np.all(np.isfinite(pts)):
            continue
        mads.append(float(np.median(np.abs(pts - np.median(pts, axis=0)))))
    static_label_counts = Counter(n["semantic_label"] for n in nodes if _is_static(n["semantic_label"]))

    b_steps = steps[at_boundary]
    i_steps = steps[inner]
    b_jump = depth_jump(consecutive[at_boundary])
    i_jump = depth_jump(consecutive[inner])
    b_mis = pair_scores(consecutive[at_boundary], MAX_PAIRS_PER_VIDEO)
    i_mis = pair_scores(consecutive[inner], MAX_PAIRS_PER_VIDEO)

    def med(a):
        a = np.asarray(a, dtype=float)
        return float(np.median(a)) if a.size else None

    sc = np.asarray(block_scales, dtype=float) if block_scales else np.zeros(0)
    return _in_units({
        "units_per_metre": scale["units_per_metre"],
        "units_per_metre_classes": scale["classes"],
        "n_pose_frames": int(len(frames)),
        "coverage": len(frames) / max(n_video_frames, 1),
        "chunks_rejected": int(telemetry.get("n_chunks_rejected", 0)),
        "n_nodes": len(nodes),
        "n_observations": len(obs),
        "obs_per_pose_frame": len(obs) / max(len(frames), 1),
        "nodes_per_100_frames": 100.0 * len(nodes) / max(len(frames), 1),
        "path_length_m": float(steps.sum()) if steps.size else 0.0,
        "step_median_m": med(steps),
        "step_p95_m": float(np.percentile(steps, 95)) if steps.size else None,
        "step_max_m": float(steps.max()) if steps.size else None,
        "object_depth_median_m": med(z_all),
        "object_depth_p10_m": float(np.percentile(z_all, 10)) if z_all.size else None,
        "object_depth_p90_m": float(np.percentile(z_all, 90)) if z_all.size else None,
        "object_depth_frac_gt10m": float(((z_all / unit) > 10).mean()) if z_all.size else None,
        "object_depth_frac_lt0p2m": float(((z_all / unit) < 0.2).mean()) if z_all.size else None,
        "n_static_nodes": int(sum(static_label_counts.values())),
        "static_nodes_measured": len(mads),
        "static_mad_median_m": med(mads),
        "static_mad_p90_m": float(np.percentile(mads, 90)) if mads else None,
        "static_nodes_per_label": float(np.mean(list(static_label_counts.values()))) if static_label_counts else None,
        "revisit_pairs": n_rev_pairs,
        "revisit_pairs_scored": len(revisit),
        "revisit_misalign_median_m": med(revisit),
        "revisit_misalign_p75_m": float(np.percentile(revisit, 75)) if revisit else None,
        "revisit_misalign_max_m": float(np.max(revisit)) if revisit else None,
        "n_boundaries": int(at_boundary.sum()),
        "boundary_step_median_m": med(b_steps),
        "inner_step_median_m": med(i_steps),
        "boundary_depth_jump_log2_median": med(b_jump),
        "inner_depth_jump_log2_median": med(i_jump),
        "boundary_misalign_median_m": med(b_mis),
        "inner_misalign_median_m": med(i_mis),
        "block_scale_min": float(sc.min()) if sc.size else None,
        "block_scale_max": float(sc.max()) if sc.size else None,
        "block_scale_final": float(sc[-1]) if sc.size else None,
    }, unit)


# Lengths that are also reported in metres (``_m`` keys stay in the backend's unit).
LENGTH_KEYS = [
    "path_length", "step_median", "step_p95", "step_max", "object_depth_median", "object_depth_p10",
    "object_depth_p90", "static_mad_median", "static_mad_p90", "revisit_misalign_median", "revisit_misalign_p75",
    "revisit_misalign_max", "boundary_step_median", "inner_step_median", "boundary_misalign_median",
    "inner_misalign_median",
]


def _in_units(metrics: dict, unit: float) -> dict:
    """Add ``*_metric`` copies of the lengths: in metres, i.e. divided by the backend's units per metre."""
    for key in LENGTH_KEYS:
        value = metrics.get(key + "_m")
        metrics[key + "_metric"] = None if value is None else value / unit
    return metrics


def _median_or_none(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def fmt(v, nd=2, pct=False, scale=1.0):
    if v is None:
        return "-"
    if isinstance(v, str):
        return v
    if pct:
        return f"{100 * v:.{nd}f}%"
    return f"{v * scale:.{nd}f}"


# Lengths are reported in metres (``_metric``: divided by the backend's units per metre) so that two
# backends with different units can be compared; the JSON keeps the raw lengths too (``_m``).
COLUMNS = [
    # key, heading, decimals, scale
    ("coverage", "pose cov. %", 0, 100),
    ("n_observations", "obs", 0, 1),
    ("nodes_per_100_frames", "nodes/100 pose frames", 1, 1),
    ("path_length_metric", "path m", 0, 1),
    ("units_per_metre", "units per metre (1 = metric)", 2, 1),
    ("object_depth_median_metric", "obj depth m", 2, 1),
    ("object_depth_frac_gt10m", "obj >10 m %", 1, 100),
    ("object_depth_frac_lt0p2m", "obj <0.2 m %", 1, 100),
    ("static_mad_median_metric", "static MAD m", 3, 1),
    ("static_nodes_per_label", "static nodes/label", 2, 1),
    ("revisit_pairs_scored", "revisits scored", 0, 1),
    ("revisit_misalign_median_metric", "revisit misalign m", 2, 1),
    ("revisit_misalign_p75_metric", "revisit misalign p75 m", 2, 1),
    ("inner_misalign_median_metric", "consecutive misalign m", 2, 1),
    ("n_boundaries", "boundaries", 0, 1),
    ("boundary_step_median_metric", "boundary step m", 2, 1),
    ("inner_step_median_metric", "inner step m", 2, 1),
    ("boundary_depth_jump_log2_median", "boundary depth jump log2", 2, 1),
    ("inner_depth_jump_log2_median", "inner depth jump log2", 2, 1),
    ("boundary_misalign_median_metric", "boundary misalign m", 2, 1),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph_root_a", required=True)
    p.add_argument("--name_a", default="A")
    p.add_argument("--graph_root_b", required=True)
    p.add_argument("--name_b", default="B")
    p.add_argument("--uids_file", required=True)
    p.add_argument("--frames_root", default="data/UCS-Bench/data_frames_1fps")
    p.add_argument("--out", required=True, help="output prefix; writes <out>.json and <out>.md")
    args = p.parse_args()

    uids = [u.strip() for u in Path(args.uids_file).read_text().splitlines() if u.strip() and not u.startswith("#")]
    rows = []
    for uid in uids:
        frames = len(list((Path(args.frames_root) / uid).glob("*.png")))
        row = {"uid": uid, "n_frames": frames, "stratum": stratum(uid), "length_class": length_class(frames)}
        for name, root in ((args.name_a, args.graph_root_a), (args.name_b, args.graph_root_b)):
            run = Path(root) / uid / "directme_mapping_run"
            graph_json, done = run / "scene_graph.json", run / "BUILD_OK"
            if not (graph_json.exists() and done.exists()):  # a graph still being written is not a graph yet
                row[name] = None
                continue
            scales = None
            sidecar = run / "scal3r_segments.json"
            if sidecar.exists():
                scales = json.loads(sidecar.read_text()).get("block_scales")
            row[name] = graph_metrics(graph_json, frames, scales)
        rows.append(row)
        a, b = row.get(args.name_a), row.get(args.name_b)
        print(f"{uid:40s} {frames:5d}f  A={'ok' if a else '-'} B={'ok' if b else '-'}", flush=True)

    both = [r for r in rows if r.get(args.name_a) and r.get(args.name_b)]

    def agg(key):
        return (_median_or_none([r[args.name_a][key] for r in both]),
                _median_or_none([r[args.name_b][key] for r in both]))

    with_scale = [r for r in both if r[args.name_a].get("units_per_metre") and r[args.name_b].get("units_per_metre")]
    lines = [f"# Scene graphs: {args.name_a} vs {args.name_b}", "",
             f"{len(both)} of {len(rows)} videos have both graphs (same detector, segmenter, tracker and mapping; "
             f"only the depth + pose backend differs). Medians over videos unless noted.", "",
             "Lengths are in metres as each backend's own unit defines them: every length of a graph is divided by "
             "its size scale (the height common object classes must have for the stored depth to be right; "
             f"estimated on {len(with_scale)} of the {len(both)} videos; box truncation makes objects look small, "
             "so the estimate runs high for both). Without an estimate a graph's unit is taken for a metre. "
             "The revisit radius is scaled the same way.", "",
             "| metric | " + args.name_a + " | " + args.name_b + " |", "|---|---:|---:|"]
    for key, heading, nd, scale in COLUMNS:
        a, b = agg(key)
        lines.append(f"| {heading} | {fmt(a, nd, scale=scale)} | {fmt(b, nd, scale=scale)} |")
    ratio = [r[args.name_b]["path_length_metric"] / max(r[args.name_a]["path_length_metric"], 1e-6) for r in both]
    if ratio:
        lines += ["", f"Median of per-video path length ratio ({args.name_b} / {args.name_a}, in metres): {np.median(ratio):.2f} "
                  f"(range {min(ratio):.2f} - {max(ratio):.2f})"]
    if with_scale:
        lines += [f"The unit itself (backend units per metre, median over the {len(with_scale)} videos where both "
                  f"could be estimated): {args.name_a} {np.median([r[args.name_a]['units_per_metre'] for r in with_scale]):.2f}, "
                  f"{args.name_b} {np.median([r[args.name_b]['units_per_metre'] for r in with_scale]):.2f}; per-video ratio "
                  f"{args.name_b}/{args.name_a} {np.median([r[args.name_b]['units_per_metre'] / r[args.name_a]['units_per_metre'] for r in with_scale]):.2f}."]
    group_keys = ["revisit_misalign_median_metric", "inner_misalign_median_metric", "static_mad_median_metric",
                  "nodes_per_100_frames", "path_length_metric"]
    for group_name, key in (("stratum", "stratum"), ("length class", "length_class")):
        lines += ["", f"## By {group_name}", "",
                  f"| {group_name} | videos | " + " | ".join(f"{h} ({n})" for n in (args.name_a, args.name_b)
                                                           for h in ("revisit misalign m", "consecutive misalign m", "static MAD m", "nodes/100f", "path m"))
                  + " |", "|---|---:|" + "---:|" * 10]
        for g in sorted(set(r[key] for r in both)):
            rs = [r for r in both if r[key] == g]
            cells = [fmt(_median_or_none([r[n][k] for r in rs]), nd)
                     for n in (args.name_a, args.name_b) for k, nd in zip(group_keys, (2, 2, 3, 1, 0))]
            lines.append(f"| {g} | {len(rs)} | " + " | ".join(cells) + " |")

    lines += ["", "## Per video", ""]
    short_cols = ["coverage", "n_observations", "path_length_metric", "object_depth_median_metric", "units_per_metre",
                  "revisit_misalign_median_metric", "boundary_depth_jump_log2_median", "inner_depth_jump_log2_median"]
    head = {k: h for k, h, _d, _s in COLUMNS}
    lines.append("| video | frames | " + " | ".join(f"{head[c]} {n}" for n in (args.name_a, args.name_b) for c in short_cols)
                  + " |")
    lines.append("|---|---:|" + "---:|" * (2 * len(short_cols)))
    for r in rows:
        cells = []
        for n in (args.name_a, args.name_b):
            m = r.get(n)
            for c in short_cols:
                cells.append(fmt(m[c], 0 if c in ("coverage", "n_observations") else 2,
                                 scale=100 if c == "coverage" else 1) if m else "-")
        lines.append(f"| {r['uid']} | {r['n_frames']} | " + " | ".join(cells) + " |")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1))
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[write] {out.with_suffix('.md')}  {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
