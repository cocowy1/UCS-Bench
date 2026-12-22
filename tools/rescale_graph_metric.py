#!/usr/bin/env python3
"""Rescale stored scene graphs to metres, from the size of the objects in them.

    python tools/rescale_graph_metric.py \\
        --graph_root_in runs/ucsbench_perception_graphs_geomfix \\
        --graph_root_out runs/ucsbench_da3_graphs_metric --uids_file uids.txt

Neither depth + pose backend yields metres: over the 28 videos rebuilt for the
SCAL3R comparison, one of DA3's units was worth between 1 and 5 metres and one
of SCAL3R's between 3 and 12, differently in every video. Graphs built from
such a backend carry their lengths (camera path, object positions, edge
distances, place centroids) in that unit, while the evaluators read them as
metres. This tool copies graphs into a new root with every length multiplied by
``metres per unit`` of that graph, estimated as in
``directme.geometry.object_scale`` from the stored observations (depth of an
object against the height of its box). What the mapping decided while it built
the graph in the old unit (which tracks merged, where places were split) is
left as it is: only what is read from the graph afterwards becomes metric.

Each output video directory mirrors the input one (everything but the graph is
symlinked, so keyframes stay reachable), with the rescaled ``scene_graph.json``,
a ``BUILD_OK`` marker and ``rescale.json`` recording the estimate.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.chdir(Path(__file__).resolve().parent.parent)
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402

from directme.geometry.object_scale import scale_from_objects, units_per_metre  # noqa: E402

LENGTH_KEYS = ("p_cam", "p_world", "centroid")


def graph_unit(graph: dict) -> dict:
    """Units per metre of a stored graph, from the height of its observed objects."""
    focal_y = [
        float(v["intrinsics_image_px"][1][1]) for v in graph.get("metadata", {}).get("geometry", {}).values()
        if isinstance(v, dict) and v.get("intrinsics_image_px")
    ]
    per_class: dict[str, list[float]] = defaultdict(list)
    if focal_y:
        fy = float(np.median(focal_y))
        for node in graph.get("nodes", []):
            for o in node.get("observations", []):
                box, p = o.get("bbox_xyxy"), o.get("p_cam")
                if box and p and len(p) == 3:
                    u = units_per_metre(float(p[2]), float(box[3]) - float(box[1]), fy, o.get("label", node.get("semantic_label", "")))
                    if u is not None and float(p[2]) < 30:
                        per_class[str(o.get("label", node.get("semantic_label")))].append(u)
    return scale_from_objects(per_class)


def scale_vec(v, k: float):
    return [float(x) * k for x in v]


def rescale_graph(graph: dict, k: float) -> dict:
    """A deep copy of the graph with every length times ``k``."""
    g = json.loads(json.dumps(graph))
    for node in g.get("nodes", []):
        for o in node.get("observations", []):
            for key in ("p_cam", "p_world"):
                if o.get(key) is not None:
                    o[key] = scale_vec(o[key], k)
        abs_pos = node.get("spatial_absolute")
        if abs_pos and abs_pos.get("p_world") is not None:
            abs_pos["p_world"] = scale_vec(abs_pos["p_world"], k)
    for e in g.get("edges", []):
        if e.get("distance_m") is not None:
            e["distance_m"] = float(e["distance_m"]) * k
    for place in g.get("place_nodes", {}).values() if isinstance(g.get("place_nodes"), dict) else g.get("place_nodes", []):
        if place.get("centroid") is not None:
            place["centroid"] = scale_vec(place["centroid"], k)
    meta = g.setdefault("metadata", {})
    for entry in meta.get("ego_pose_timeline", []):
        T = entry.get("T_world_from_camera")
        if T is not None:  # only the translation of the pose: the rotation is what it was
            for row in T[:3]:
                row[3] = float(row[3]) * k
        if entry.get("translation") is not None:
            entry["translation"] = scale_vec(entry["translation"], k)
    telemetry = meta.get("drift_telemetry")
    if isinstance(telemetry, dict):
        if telemetry.get("cumulative_translation_m") is not None:
            telemetry["cumulative_translation_m"] = float(telemetry["cumulative_translation_m"]) * k
        telemetry["per_chunk_jump_m"] = [[cid, float(jump) * k] for cid, jump in telemetry.get("per_chunk_jump_m", [])]
        # how far the shared frames of two chunks disagreed: a length too (the unit found per chunk is a ratio, it stays)
        telemetry["per_chunk_overlap_drift_m"] = [
            [cid, None if drift is None else float(drift) * k] for cid, drift in telemetry.get("per_chunk_overlap_drift_m", [])
        ]
    meta.setdefault("rescale", {})["metres_per_unit"] = k
    return g


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph_root_in", required=True)
    p.add_argument("--graph_root_out", required=True)
    p.add_argument("--uids_file", required=True)
    p.add_argument("--dry_run", action="store_true", help="only print the estimates")
    args = p.parse_args()

    uids = [u.strip() for u in Path(args.uids_file).read_text().splitlines() if u.strip() and not u.startswith("#")]
    n_done = n_unscaled = 0
    for uid in uids:
        run_in = Path(args.graph_root_in) / uid / "directme_mapping_run"
        graph_json = run_in / "scene_graph.json"
        if not graph_json.exists():
            print(f"{uid:44s} no graph under {args.graph_root_in}")
            continue
        graph = json.loads(graph_json.read_text())
        scale = graph_unit(graph)
        unit = scale["units_per_metre"]
        classes = ", ".join(f"{c} {v['units_per_metre']:.2f} (n={v['n']})" for c, v in scale["classes"].items())
        if unit is None:
            print(f"{uid:44s} unit not estimable ({classes or 'no known class'}): copied unchanged")
        else:
            print(f"{uid:44s} unit {unit:.3f} per metre -> x{1 / unit:.2f} ({classes})")
        if args.dry_run:
            continue
        run_out = Path(args.graph_root_out) / uid / "directme_mapping_run"
        run_out.mkdir(parents=True, exist_ok=True)
        for entry in run_in.iterdir():  # keyframes and everything else stay where they are
            if entry.name == "scene_graph.json":
                continue
            link = run_out / entry.name
            if not link.exists() and not link.is_symlink():
                os.symlink(os.path.relpath(entry, run_out), link)
        (run_out / "scene_graph.json").write_text(json.dumps(rescale_graph(graph, 1.0 / unit if unit else 1.0)))
        (run_out / "rescale.json").write_text(json.dumps({
            "uid": uid, "source": str(run_in), "units_per_metre": unit, "classes": scale["classes"],
            "metres_per_unit": 1.0 / unit if unit else 1.0,
        }, indent=1) + "\n")
        (run_out / "BUILD_OK").unlink(missing_ok=True)
        (run_out / "BUILD_OK").write_text(f"rescaled copy of {run_in}, x{1.0 / unit if unit else 1.0:.3f}\n")
        n_done += 1 if unit else 0
        n_unscaled += 0 if unit else 1
    if not args.dry_run:
        print(f"[write] {n_done} graphs rescaled, {n_unscaled} copied unchanged -> {args.graph_root_out}")


if __name__ == "__main__":
    main()
