#!/usr/bin/env python3
"""Export a world-frame dense PLY for a DA3-built benchmark graph.

The benchmark graph roots only keep ``scene_graph.json`` — the DA3 depth maps
were never written to disk, so the demo's ``export_dense_map`` (which reads
SCAL3R depth files) cannot be used. This tool re-runs DA3 over the video's
1-fps frames and places every frame's points with the pose the graph stores
for that frame, so the cloud lands in the coordinate system the viewer and
the scene graph use.

DA3's unit is not the graph's: it is whatever one inference makes of it, and
the graph's chunks of 300 frames are not the small batches used here. Each
batch's depth is therefore scaled by the ratio of the depth the graph stored
for an object to the depth the batch gives the same box (median over the
objects of the frames a batch and a graph chunk share). The first version
placed each batch by one frame's pose alone, in its own unit, which broke the
floor of the cloud into pieces at different heights.

    CUDA_VISIBLE_DEVICES=0 python tools/export_da3_dense_map.py \\
        --graph runs/.../<uid>/directme_mapping_run/scene_graph.json \\
        --frames_root data/UCS-Bench/data_frames_1fps \\
        --out tmp/dense_2c0c6508.ply
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO_ROOT = Path(__file__).resolve().parent.parent


def frame_index(path: Path) -> int:
    return int(path.stem.split("_")[-1])


def depth_units_per_batch_unit(
    frames: list[tuple[int, Path]],
    outputs: list,
    batch: int,
    observations: dict[int, list[dict]],
    chunk_of: dict[int, int],
) -> dict[int, float]:
    """Graph units per unit of the batch each frame was in, keyed by frame index.

    Read per batch and graph chunk (a batch that straddles a boundary of the
    graph meets two units): the median, over the objects of the frames they
    share, of the depth the graph stored for an object over the depth the
    batch gives its box. A pair that shares no object takes the median of the
    video.
    """
    from directme.geometry.unprojection import robust_bbox_depth

    readings: dict[tuple[int, int], list[float]] = defaultdict(list)
    for i, ((fi, _path), out) in enumerate(zip(frames, outputs)):
        for obs in observations.get(fi, []):
            box, p = obs.get("bbox_xyxy"), obs.get("p_cam")
            if not box or not p or out.depth is None or not float(p[2]) > 0:
                continue
            try:  # the box's depth as the engine read it: its central window, clipped
                depth = float(robust_bbox_depth(tuple(float(v) for v in box), out.depth, image_to_depth=out.image_to_depth))
            except ValueError:
                continue
            if depth > 0:
                readings[(i // batch, chunk_of.get(fi, 0))].append(float(p[2]) / depth)
    every = [r for values in readings.values() for r in values]
    scale = {}
    for i, (fi, _path) in enumerate(frames):
        values = readings.get((i // batch, chunk_of.get(fi, 0)))
        scale[fi] = float(np.median(values)) if values else (float(np.median(every)) if every else 1.0)
    if not every:
        print("[da3] no stored object could be compared with the batch depth: the depth is left in DA3's unit")
    return scale


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", required=True)
    parser.add_argument("--frames_root", default="data/UCS-Bench/data_frames_1fps")
    parser.add_argument("--out", required=True)
    parser.add_argument("--stride", type=int, default=4, help="image pixel sampling stride")
    parser.add_argument("--batch", type=int, default=6, help="frames per DA3 inference call (joint attention is quadratic)")
    parser.add_argument("--depth_min", type=float, default=0.15)
    parser.add_argument("--depth_max", type=float, default=20.0)
    parser.add_argument("--max_points", type=int, default=2_000_000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from PIL import Image

    from directme.perception.adapters.depth_anything3 import DepthAnything3Adapter

    graph = json.loads(Path(args.graph).read_text(encoding="utf-8"))
    timeline = graph["metadata"]["ego_pose_timeline"]
    geometry = graph["metadata"].get("geometry", {})

    # Graph poses keyed by frame index.
    pose_of: dict[int, list] = {}
    chunk_of: dict[int, int] = {}
    for i, rec in enumerate(timeline):
        fi = int(rec.get("frame_index", i))
        if rec.get("T_world_from_camera"):
            pose_of[fi] = rec["T_world_from_camera"]
            chunk_of[fi] = int(rec.get("chunk_id", 0))
    observations: dict[int, list[dict]] = defaultdict(list)
    for node in graph.get("nodes", []):
        for o in node.get("observations", []):
            observations[int(o["frame_index"])].append(o)

    # <root>/<uid>/directme_mapping_run/scene_graph.json -> uid
    uid = Path(args.graph).parent.parent.name
    frames_dir = Path(args.frames_root) / uid
    frames = [
        (frame_index(p), p)
        for p in sorted(frames_dir.glob("frame_*.png"), key=frame_index)
        if frame_index(p) in pose_of  # a frame without a pose (a rejected chunk) has no place in the world
    ]
    if not frames:
        raise SystemExit(f"no frames with a pose in the graph under {frames_dir}")

    print(f"[da3] inferring {len(frames)} frames on {args.device} ...")
    adapter = DepthAnything3Adapter(device=args.device)
    outputs: list = []
    for start in range(0, len(frames), args.batch):
        outputs.extend(adapter.infer([str(p) for _fi, p in frames[start:start + args.batch]]))
        print(f"[da3] batch {start // args.batch + 1}: {len(outputs)}/{len(frames)}")
    if not outputs:
        raise SystemExit("DA3 returned no outputs")

    scale = depth_units_per_batch_unit(frames, outputs, args.batch, observations, chunk_of)
    scales = np.asarray(list(scale.values()))
    print(f"[da3] graph units per batch unit: median {np.median(scales):.3f}, {scales.min():.3f} to {scales.max():.3f}")

    all_points: list[np.ndarray] = []
    all_colors: list[np.ndarray] = []
    for (fi, path), out in zip(frames, outputs):
        T = np.asarray(pose_of[fi], dtype=np.float64)
        depth = np.asarray(out.depth, dtype=np.float32)
        intr = np.asarray(out.intrinsics, dtype=np.float64)
        image_to_depth = out.image_to_depth

        with Image.open(path) as im:
            image = np.asarray(im.convert("RGB"))
        h, w = image.shape[:2]
        ys, xs = np.mgrid[0:h:args.stride, 0:w:args.stride]
        u = xs.astype(np.float64).ravel()
        v = ys.astype(np.float64).ravel()

        # Map image pixels onto DA3's processed depth grid to fetch z.
        if image_to_depth is not None:
            m = np.asarray(image_to_depth, dtype=np.float64)
            ones = np.ones_like(u)
            du = m[0, 0] * u + m[0, 1] * v + m[0, 2] * ones
            dv = m[1, 0] * u + m[1, 1] * v + m[1, 2] * ones
        else:
            du, dv = u, v
        dh, dw = depth.shape
        du = np.clip(du, 0, dw - 1).astype(np.int32)
        dv = np.clip(dv, 0, dh - 1).astype(np.int32)
        z = depth[dv, du] * scale[fi]
        valid = np.isfinite(z) & (z >= args.depth_min) & (z <= args.depth_max)
        if not valid.any():
            continue
        u, v, z = u[valid], v[valid], z[valid]

        # Unproject in image-pixel space with the graph's stored intrinsics,
        # falling back to scaling DA3's processed-grid intrinsics.
        geo = geometry.get(str(chunk_of[fi])) or {}
        k_img = geo.get("intrinsics_image_px")
        if k_img is not None:
            k_img = np.asarray(k_img, dtype=np.float64)
        else:
            k_img = intr.copy()
            k_img[0, 0] *= w / dw
            k_img[0, 2] *= w / dw
            k_img[1, 1] *= h / dh
            k_img[1, 2] *= h / dh
        fx, fy, cx, cy = k_img[0, 0], k_img[1, 1], k_img[0, 2], k_img[1, 2]
        x_cam = (u - cx) / fx * z
        y_cam = (v - cy) / fy * z
        cam = np.column_stack([x_cam, y_cam, z, np.ones_like(z)])
        world = (T @ cam.T).T[:, :3]

        colors = image[v.astype(np.int32), u.astype(np.int32)]
        all_points.append(world.astype(np.float32))
        all_colors.append(colors.astype(np.uint8))

    pts = np.concatenate(all_points)
    cols = np.concatenate(all_colors)
    if args.max_points and len(pts) > args.max_points:
        keep = np.linspace(0, len(pts) - 1, args.max_points, dtype=np.int64)
        pts, cols = pts[keep], cols[keep]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\ncomment DirectMe DA3 dense map in scene graph world frame\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(pts.tolist(), cols.tolist()):
            f.write(f"{x:.3f} {y:.3f} {z:.3f} {r} {g} {b}\n")
    print(f"[SAVE] {out} ({len(pts)} points, {out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
