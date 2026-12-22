"""One coordinate convention and one observation format for live and recorded maps."""
import base64
import gzip
import io
import json

import numpy as np
from PIL import Image

from directme.perception.artifacts import _depth_to_rgb, _draw_tracking, _load_frame_rgb


def jpeg(image):
    image.thumbnail((640, 480))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def snapshot(graph, pose, replay=False):
    index = pose["frame_index"]
    nodes = {}
    hits = {}
    for node in graph["nodes"]:
        if replay:
            seen = [o for o in node["observations"] if o["frame_index"] <= index]
            if not seen:
                continue
            point = max(seen, key=lambda o: o["frame_index"])["p_world"]
        else:
            point = node["spatial_absolute"]["p_world"]
        hits[node["node_id"]] = len({o["frame_index"] for o in (seen if replay else node["observations"])})
        nodes[node["node_id"]] = [node["semantic_label"], *point]
    edges = [[e["source"], e["target"]] for e in graph["edges"]
             if e["source"] in nodes and e["target"] in nodes]
    # Optical axis is camera +Z. Translation and walking direction do not affect it.
    transform = pose.get("T_world_from_camera")
    forward = [transform[i][2] for i in range(3)] if transform is not None else None
    return dict(index=index, time=pose["timestamp"], nodes=nodes, hits=hits, edges=edges,
                forward=forward,
                path=[p["translation"] for p in graph["metadata"]["ego_pose_timeline"]
                      if p["frame_index"] <= index], images=[], points=[])


def replay_frames(root):
    bundle = root / "aligned.jsonl.gz"
    if not bundle.is_file():
        raise ValueError("Missing aligned replay. Run python -m directme.demo.online_web.build_replay")
    with gzip.open(bundle, "rt") as stream:
        for index, line in enumerate(stream):
            frame = json.loads(line)
            if frame["index"] != index or len(frame["path"]) != index + 1:
                raise ValueError("Inconsistent replay timeline")
            yield frame


def rgb_points(fp, pose, rgb, stride=7, scale=1.0, filter_edges=False, packed=False):
    """Sample in processed pixels, color in original pixels, output in map space."""
    y, x = np.mgrid[:fp.depth.shape[0]:stride, :fp.depth.shape[1]:stride]
    original = getattr(fp, "unmasked_depth", None) if packed else None
    z = (original if original is not None else fp.depth)[y, x]
    ok = np.isfinite(z) & (z > 0)
    if filter_edges and min(z.shape) > 2:
        # Discard depth discontinuities that otherwise create floating streaks.
        padded = np.pad(z, 1, mode="edge")
        for neighbor in (padded[2:, 1:-1], padded[:-2, 1:-1], padded[1:-1, 2:], padded[1:-1, :-2]):
            ok &= np.abs(neighbor - z) < .12 * z
    uv = np.stack((x[ok], y[ok], np.ones(ok.sum())))
    camera = np.linalg.solve(fp.intrinsics, uv) * z[ok] * scale
    pixels = np.rint(np.linalg.solve(fp.image_to_depth if fp.image_to_depth is not None else np.eye(3), uv)[:2]).astype(int)
    u, v = pixels
    valid = (u >= 0) & (v >= 0) & (u < rgb.width) & (v < rgb.height)
    world = pose.transform_points(camera[:, valid].T)
    colors = np.asarray(rgb)[v[valid], u[valid]]
    if packed:
        # Full resolution for drawing. Keep a small world-space sample for the
        # floor estimator and view bounds, including on legacy browser clients.
        extra = {}
        if original is not None:
            # Only the raw comparison layer includes rejected pixels. Floor fitting
            # uses the same valid geometry as localization and registration.
            excluded = fp.depth[y, x] == 0
            inside = ~excluded[ok][valid]
            world = world[inside]
            preview_colors = colors[inside]
            bits = np.packbits(excluded, bitorder="little")
            extra["excluded"] = base64.b64encode(bits).decode("ascii")
        else:
            preview_colors = colors
        samples = max(1, len(world) // 1200)
        preview = [p + c for p, c in zip(world[::samples].tolist(), preview_colors[::samples].tolist())]
        depth = np.zeros(z.shape, dtype="<f4")
        color = np.zeros((*z.shape, 3), dtype=np.uint8)
        keep = ok.copy()
        keep[ok] = valid
        depth[keep] = z[keep]
        color[keep] = colors
        # Byte planes compress better than interleaved float and RGB values.
        raw = depth.view(np.uint8).reshape(*z.shape, 4).transpose(2, 0, 1).tobytes()
        raw += color.transpose(2, 0, 1).tobytes()
        return preview, dict(width=z.shape[1], height=z.shape[0], count=int(keep.sum()),
                             rays=(pose.rotation @ np.linalg.inv(fp.intrinsics) * scale).tolist(),
                             origin=pose.translation.tolist(), data=base64.b64encode(raw).decode("ascii"), **extra)
    return [p + c for p, c in zip(world.round(5).tolist(), colors.tolist())]



def analysis_frame(graph, record, fp, pose, *, scale, replay=False, synthetic=False, dense=False):
    """Build the payload at commit time. Units and image mapping come from the engine."""
    data = snapshot(graph, record, replay=replay)
    rows = graph["metadata"]["mapping_quality"]
    quality = rows[-1]
    requested = sum(row["requested"] for row in rows)
    accepted = sum(row["accepted"] for row in rows)
    if replay:
        requested = accepted = record["frame_index"] + 1
    data["quality"] = dict(accepted=accepted, requested=requested, overlap=quality["overlap"],
                           scale=scale, retries=sum(int(row["retried"]) for row in rows),
                           rejected=sum(int(bool(row["error"])) for row in rows))
    if quality.get("valid_region_mask"):
        data["quality"]["masked_depth_pixels"] = fp.frame.metadata.get("masked_depth_pixels", 0)
    if fp.intrinsics is not None and fp.depth is not None:
        # Use only measurements, never the node's fused centroid.
        geometry = record.get("intrinsics_image_px")
        errors = []
        outside = 0
        if geometry is not None:
            for node in graph["nodes"]:
                for obs in node["observations"]:
                    if obs["frame_index"] != fp.frame.index or not obs.get("bbox_xyxy"):
                        continue
                    cam = pose.rotation.T @ (np.asarray(obs["p_world"])-pose.translation)
                    if cam[2] <= 0:
                        outside += 1
                        continue
                    uv = (np.asarray(geometry) @ cam)[:2] / cam[2]
                    box = np.array(obs["bbox_xyxy"]).reshape(2, 2)
                    errors.append(np.linalg.norm(uv-box.mean(0)))
                    outside += int(np.any((uv < box[0]-2) | (uv > box[1]+2)))
        data["quality"].update(projected=len(errors), outside_box=outside,
                               median_offset_px=round(float(np.median(errors)),2) if errors else None)
    if synthetic:
        return data
    if fp.frame.index != record["frame_index"] or not np.allclose(pose.matrix,record["T_world_from_camera"]):
        raise ValueError("Mapping frame does not match the stored camera pose")
    rgb = _load_frame_rgb(fp.frame)
    if fp.depth is not None and fp.intrinsics is not None:
        if fp.image_to_depth is None and rgb.size != fp.depth.shape[::-1]:
            raise ValueError("Missing RGB-to-depth transform for different pixel grids")
        if dense:
            data["points"], data["cloud"] = rgb_points(fp, pose, rgb, stride=1, scale=scale, packed=True)
        else:
            data["points"] = rgb_points(fp, pose, rgb, stride=7 if replay else 10, scale=scale)
    data["images"] = [jpeg(rgb), jpeg(_depth_to_rgb(fp.depth)) if fp.depth is not None else None,
                      jpeg(_draw_tracking(fp))]
    return data


def fusion_snapshot(voxels, graph):
    """Pack the current surface alone. Previous snapshots remain independently seekable."""
    samples = voxels.samples
    raw = samples[:, :3].astype("<f4").tobytes() + samples[:, 3:].round().astype(np.uint8).tobytes()
    history = {}
    for node in graph["nodes"]:
        history[node["node_id"]] = dict(
            state=node["attributes"].get("map_state", "unseen"),
            observations=[[o["frame_index"], o["timestamp"], *o["p_world"]] for o in node["observations"]])
    return dict(fusion=dict(graph["metadata"]["fusion"], data=base64.b64encode(raw).decode("ascii")),
                objectHistory=history)
