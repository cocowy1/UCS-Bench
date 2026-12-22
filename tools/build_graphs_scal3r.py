#!/usr/bin/env python3
"""Build DirectMe scene graphs from whole-video SCAL3R results.

Companion of ``tools/scal3r_run_video.py``, which leaves its results in
``<pass1_root>/<uid>/scal3r_output``. Detection, segmentation, tracking and
mapping are those of the DA3 graphs (``tools/build_missing_graphs.py``); only
the depth + pose backend changes, so the two graph sets differ in geometry and
in nothing else.

    CUDA_VISIBLE_DEVICES=0 python tools/build_graphs_scal3r.py \\
        --pass1_root runs/ucsbench_scal3r_pass1 --graph_root runs/ucsbench_scal3r_graphs \\
        --uids_file uids.txt

The output has the layout the evaluators read
(``<graph_root>/<uid>/directme_mapping_run/scene_graph.json``) and a
``BUILD_OK`` marker once a video is complete, so the command is resumable.

Scale. One unit of a SCAL3R world frame is worth an arbitrary number of
metres, different for every video (0.004 to 0.5 units per metre in the videos
rebuilt here, against 0.19 to 0.98 for DA3), and it changes from one block to
the next: the scale that SCAL3R's block alignment accumulates moves by 1.3x to
2.7x per block, 2x to 3x over 200 frames, 30x to 100x over 1200. Everything
downstream assumes metres, so before anything is mapped the height of common
object classes is read on frames of every block (``--unit_frames`` frames over
the video, at least three per block) and every block is scaled to metres on its
own, the blocks joined end to end (``directme.geometry.object_scale``); what was
read is written to the sidecar. ``--unit objects`` scales a whole video by one
number instead. A video on which no object of known height is found is not
built at all, since every threshold of the engine would then act in a unit of
unknown size, unless ``--unit none`` keeps the raw unit.

Poses. A SCAL3R result is one run over the whole video, so every frame is
already in one world frame and the poses are used as they are
(``mapping.reanchor_chunks=false``): cutting the frames into chunks only bounds
memory. Where the camera position jumps by more than ``--max_per_frame_jump_m``
between two frames, SCAL3R's block alignment failed; the sequence is cut there
and the frames after the cut are moved so that the first one takes the pose of
the frame before it. Nothing is dropped, whereas a DA3 chunk with such a jump
is rejected as a whole.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

os.chdir(Path(__file__).resolve().parent.parent)  # repo root (for configs/)
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402

from directme.perception.base import PerceptionBackend  # noqa: E402


def _strip_mcq_uid(video_uid: str) -> str:
    import re

    video_uid = (video_uid or "").strip()
    matches = list(re.finditer(r"mcq", video_uid, flags=re.IGNORECASE))
    if not matches:
        return video_uid
    i = matches[-1].start() - 1
    while i >= 0 and video_uid[i] in "-_":
        i -= 1
    return video_uid[: i + 1]


class _WorldPoseBackend(PerceptionBackend):
    """Gives the engine the precomputed world poses instead of re-anchoring chunks, and metres instead of units.

    ``metres_per_unit`` is one number, or one per frame when every segment of the video has its own.
    """

    def __init__(self, inner: PerceptionBackend, world_poses: list, metres_per_unit: float | list = 1.0):
        self.inner = inner
        self.world_poses = world_poses
        self.metres_per_unit = metres_per_unit

    def process_chunk(self, frames, chunk_id):
        chunk = self.inner.process_chunk(frames=frames, chunk_id=chunk_id)
        for fp in chunk.frames:
            fp.local_pose = self.world_poses[fp.frame.index]
            k = self.metres_per_unit[fp.frame.index] if isinstance(self.metres_per_unit, list) else self.metres_per_unit
            if k != 1.0 and fp.depth is not None:
                fp.depth = fp.depth * k
        return chunk


def segments_of(scales: list[float]) -> list[int]:
    """Segment of every frame: SCAL3R's exported scale is constant inside a block and changes at its boundaries."""
    segment_of, start = [], 0
    for f in range(len(scales)):
        if f > start and abs(scales[f] - scales[start]) > 1e-4 * max(1.0, abs(scales[start])):
            start = f
        segment_of.append(start)
    order = {start: b for b, start in enumerate(sorted(set(segment_of)))}
    return [order[s] for s in segment_of]


def frames_per_segment(segment_of: list[int], per_segment: int) -> list[int]:
    """``per_segment`` frames spread over every segment (fewer for a shorter one)."""
    n_segments = max(segment_of) + 1
    bounds = [0] + [f for f in range(1, len(segment_of)) if segment_of[f] != segment_of[f - 1]] + [len(segment_of)]
    picks = set()
    for a, b in zip(bounds[:-1], bounds[1:]):
        picks.update(np.linspace(a, b - 1, min(per_segment, b - a)).round().astype(int).tolist())
    assert len(bounds) - 1 == n_segments
    return sorted(picks)


def estimate_unit(depth_backend, detector, segmenter, frames, frame_indices: list) -> dict:
    """SCAL3R units per metre, from the height of objects of known classes on the sampled frames.

    Besides the scale over all the sampled frames (``scale_from_objects``), the
    single readings ``observations`` (position of the frame in ``frames``,
    label, units per metre) and ``floor_units`` (position of the frame, depth of
    the floor at the bottom of the frame, where there is one), so that a caller
    can scale the video segment by segment.
    """
    from PIL import Image

    from directme.geometry.object_scale import scale_from_objects, units_per_metre
    from directme.geometry.unprojection import intrinsics_in_image_pixels, unproject_bbox_center, unproject_mask_centroid

    if getattr(depth_backend, "precomputed_root", None) is None:
        raise RuntimeError("the SCAL3R adapter has no precomputed_root: it would run SCAL3R instead of reading the result")
    sampled = [frames[i] for i in frame_indices]
    perceived = {frame.index: out for frame, out in zip(sampled, depth_backend.infer_frames(sampled, chunk_id=-1))}
    per_class: dict[str, list[float]] = {}
    observations: list[tuple[int, str, float]] = []
    floor_units: dict[int, float] = {}
    for pos in frame_indices:
        frame = frames[pos]
        out = perceived.get(frame.index)
        if out is None or out.depth is None or out.intrinsics is None or not frame.image_path:
            continue
        with Image.open(frame.image_path) as im:
            image = np.asarray(im.convert("RGB"))
        focal_y = float(intrinsics_in_image_pixels(out.intrinsics, out.image_to_depth)[1, 1])
        detections = detector.detect(image)
        if segmenter is not None and detections:
            detections = segmenter.refine(image, detections)
        for det in detections:
            try:  # the depth of the object, as the engine will store it for this observation
                p_cam = (unproject_mask_centroid(det.mask, out.depth, out.intrinsics, image_to_depth=out.image_to_depth)
                         if det.mask is not None else
                         unproject_bbox_center(det.bbox_xyxy, out.depth, out.intrinsics, image_to_depth=out.image_to_depth))
            except ValueError:
                continue
            if p_cam is None or not np.all(np.isfinite(p_cam)):
                continue
            box_height = float(det.bbox_xyxy[3]) - float(det.bbox_xyxy[1])
            u = units_per_metre(float(p_cam[2]), box_height, focal_y, det.label)
            if u is not None:
                per_class.setdefault(det.label, []).append(u)
                observations.append((pos, det.label, u))
        height, width = out.depth.shape[:2]
        patch = np.asarray(out.depth[height - 6:height - 1, width // 2 - 8:width // 2 + 8], dtype=float)
        patch = patch[np.isfinite(patch) & (patch > 0)]
        if patch.size:
            floor_units[pos] = float(np.median(patch))
    scale = scale_from_objects(per_class)
    scale.update(observations=observations, floor_units=floor_units)
    return scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pass1_root", required=True, help="output of tools/scal3r_run_video.py")
    parser.add_argument("--graph_root", required=True)
    parser.add_argument("--frames_root", default="data/UCS-Bench/data_frames_1fps")
    parser.add_argument("--uids_file", default="", help="one uid per line (default: every video under --pass1_root)")
    parser.add_argument("--uids", nargs="*", default=[], help="uids on the command line")
    parser.add_argument("--perception_device", default="cuda")
    parser.add_argument("--max_chunk_frames", type=int, default=300, help="memory bound only: poses are not re-anchored")
    parser.add_argument("--max_per_frame_jump_m", type=float, default=5.0,
                        help="cut the sequence where the camera moves more than this between two frames")
    parser.add_argument("--detection_stride", type=int, default=1)
    parser.add_argument("--score_threshold", type=float, default=0.15)
    parser.add_argument("--class_limit", type=int, default=300)
    parser.add_argument("--max_perception_frames", type=int, default=0)
    parser.add_argument("--use_sam2", action="store_true", default=True)
    parser.add_argument("--disable_scene_tag", action="store_true")
    parser.add_argument(
        "--oom_policy", choices=["halve", "abort"], default="halve",
        help="halve: retry an OOM'd video with half --max_chunk_frames (default); abort: skip it",
    )
    parser.add_argument("--done_marker", default="BUILD_OK")
    parser.add_argument("--unit", choices=["segments", "objects", "none"], default="segments",
                        help="segments (default): one scale per SCAL3R block, from the height of common object classes "
                             "seen in it, since the unit drifts from block to block; objects: one scale for the video, "
                             "the same way; none: SCAL3R's raw unit")
    parser.add_argument("--unit_frames", type=int, default=48, help="frames spread over the video the scale is read off")
    args = parser.parse_args()

    repo = Path.cwd()
    uids = [u.strip() for u in args.uids if u.strip()]
    if args.uids_file:
        uids += [l.strip() for l in open(args.uids_file) if l.strip() and not l.startswith("#")]
    if not uids:
        uids = sorted(p.name for p in Path(args.pass1_root).iterdir() if (p / "SCAL3R_OK").exists())
    uids = [_strip_mcq_uid(u) for u in uids]

    import torch
    from directme.config import DirectMeConfig, MappingConfig
    from directme.geometry.object_scale import MIN_OBS_PER_CLASS, scale_from_objects, scale_per_segment, scale_poses, scale_segments
    from directme.mapping.offline_engine import OfflineMappingEngine
    from directme.mapping.pose_propagation import reanchor_at_jumps
    from directme.perception.adapters.open_vocab_tracking import (
        OpenVocabularyTrackingAdapter,
        Sam2MaskRefiner,
        SimpleIoUAppearanceTracker,
        YoloWorldDetector,
    )
    from directme.perception.adapters.composed import build_unified_perception_backend
    from directme.perception.adapters.scal3r import Scal3ROutputReader
    from directme.perception.test_perception_stack import _list_images, _load_classes_from_yaml, _make_video_frames

    yolo_weights = str(repo / "ckpts/yolo/yolov8m-worldv2.pt")
    classes = _load_classes_from_yaml(str(repo / "directme/perception/adapters/Object.yaml"), class_limit=args.class_limit)
    detector = YoloWorldDetector(
        weights=yolo_weights, classes=classes, score_threshold=args.score_threshold, device=args.perception_device,
    )
    segmenter = None
    if args.use_sam2:
        segmenter = Sam2MaskRefiner(
            checkpoint=str(repo / "ckpts/sam2/sam2.1_hiera_base_plus.pt"),
            config="configs/sam2.1/sam2.1_hiera_b+.yaml",
            device=args.perception_device,
        )
    backend = build_unified_perception_backend(
        depth_backend="scal3r",
        tracker=OpenVocabularyTrackingAdapter(
            detector=detector, segmenter=segmenter, tracker=SimpleIoUAppearanceTracker(),
            detection_stride=args.detection_stride,
        ),
        device=args.perception_device,
        # only read in precomputed mode; the values are required by the factory
        scal3r_config=str(repo / "configs/scal3r/scal3r.yaml"),
        scal3r_checkpoint=str(repo / "ckpts/scal3r/scal3r.pt"),
        scal3r_work_dir=str(Path(args.graph_root) / "_scal3r_work_unused"),
        enable_scene_tag=not args.disable_scene_tag,
    )
    reader = Scal3ROutputReader()

    n_ok = n_skip = n_fail = 0
    for i, uid in enumerate(uids):
        graph_json = Path(args.graph_root) / uid / "directme_mapping_run" / "scene_graph.json"
        done_file = graph_json.parent / args.done_marker
        if graph_json.exists() and done_file.exists():
            print(f"[scal3r] ({i + 1}/{len(uids)}) {uid}: exists, skip", flush=True)
            n_skip += 1
            continue
        result_dir = Path(args.pass1_root) / uid / "scal3r_output"
        if not (Path(args.pass1_root) / uid / "SCAL3R_OK").exists():
            print(f"[scal3r] ({i + 1}/{len(uids)}) {uid}: no SCAL3R_OK under {args.pass1_root}, skip", flush=True)
            n_fail += 1
            continue
        try:
            image_paths = _list_images(
                Path(args.frames_root) / uid, max_images=args.max_perception_frames or None,
            )
            frames = _make_video_frames(image_paths)
            index = reader.index(result_dir)
            if index.n_frames != len(frames):
                raise ValueError(f"SCAL3R result has {index.n_frames} frames, the video has {len(frames)}")
            backend.depth.precomputed_root = result_dir  # from here on the adapter only reads that result

            # The unit first: the jump threshold below is in metres, and so is everything the engine maps.
            unit = {"units_per_metre": None, "classes": {}}
            metres_per_unit: float | list = 1.0  # one per frame when every segment has its own
            segment_of, seg_units = [], []
            if args.unit == "segments":
                segment_of = segments_of(index.scales)
                # 6 frames per block at least: with 3, a 1200-frame museum video left most of its 39 blocks with fewer
                # readings of a person than the 3 the scale of a block needs
                per_segment = max(6, -(-args.unit_frames // (max(segment_of) + 1)))  # a single block: as --unit objects
                picks = frames_per_segment(segment_of, per_segment)
                measured = estimate_unit(backend.depth, detector, segmenter, frames, picks)
                n_segments = max(segment_of) + 1
                seen = [defaultdict(list) for _ in range(n_segments)]
                floor = [[] for _ in range(n_segments)]
                for pos, label, u in measured["observations"]:
                    seen[segment_of[pos]][label].append(u)
                for pos, d in measured["floor_units"].items():
                    floor[segment_of[pos]].append(d)
                min_obs = MIN_OBS_PER_CLASS if n_segments == 1 else 3  # one block only: the rule of --unit objects
                seg_units = scale_per_segment(seen, [float(np.median(f)) if f else None for f in floor], min_obs=min_obs)
                unit = {"units_per_metre": float(np.median(seg_units)) if all(u is not None for u in seg_units) else None,
                        "classes": measured["classes"], "per_segment": seg_units,
                        "readings_per_segment": [sum(len(v) for v in classes.values()) for classes in seen],
                        "classes_per_segment": [scale_from_objects(classes, min_obs=min_obs, plausible=None)["classes"] for classes in seen]}
                if unit["units_per_metre"] is not None:
                    metres_per_unit = [1.0 / seg_units[b] for b in segment_of]
                    scaled = scale_segments(index.poses, seg_units, segment_of)
            elif args.unit == "objects":
                picks = sorted(set(np.linspace(0, len(frames) - 1, min(args.unit_frames, len(frames))).round().astype(int).tolist()))
                unit = estimate_unit(backend.depth, detector, segmenter, frames, picks)
                if unit["units_per_metre"] is not None:
                    metres_per_unit = 1.0 / unit["units_per_metre"]
                    scaled = scale_poses(index.poses, metres_per_unit)
            else:
                scaled = index.poses
            if args.unit != "none" and unit["units_per_metre"] is None:
                raise RuntimeError(
                    "the unit of this reconstruction could not be read off objects of known height; built as it is, "
                    "every metre threshold of the engine would act in a unit of unknown size. Pass --unit none to keep "
                    "SCAL3R's raw unit anyway")
            world, cut_after = reanchor_at_jumps(scaled, args.max_per_frame_jump_m)
            raw_centers = np.asarray([p.translation for p in scaled])
            world_centers = np.asarray([p.translation for p in world])
            classes = ", ".join(f"{name} {v['units_per_metre']:.2f} (n={v['n']})" for name, v in unit["classes"].items())
            unit_text = "not estimated (raw)" if unit["units_per_metre"] is None else f"{unit['units_per_metre']:.3f} per metre"
            if seg_units:
                unit_text += (f" median of {len(seg_units)} segments, {min(seg_units):.3f} to {max(seg_units):.3f}"
                              f" ({max(seg_units) / min(seg_units):.1f}x)")
            print(f"[scal3r] ({i + 1}/{len(uids)}) {uid}: {len(frames)} frames, unit {unit_text} from {classes or 'no known class'}; "
                  f"{len(cut_after)} cut(s) at {cut_after[:12]}, path "
                  f"{np.linalg.norm(np.diff(raw_centers, axis=0), axis=1).sum():.1f} -> "
                  f"{np.linalg.norm(np.diff(world_centers, axis=0), axis=1).sum():.1f} m, "
                  f"block scale {min(index.scales):.2f}-{max(index.scales):.2f}", flush=True)

            # Fresh tracker and engine per video: track ids must not leak across
            # videos, and a graph left by an interrupted run is rebuilt.
            if graph_json.parent.exists():
                shutil.rmtree(graph_json.parent, ignore_errors=True)
            backend.tracker = OpenVocabularyTrackingAdapter(
                detector=detector, segmenter=segmenter, tracker=SimpleIoUAppearanceTracker(),
                detection_stride=args.detection_stride,
            )
            chunk = max(1, int(args.max_chunk_frames))
            t0 = time.time()
            for attempt in range(3):
                engine = OfflineMappingEngine(
                    backend=_WorldPoseBackend(backend, world, metres_per_unit),
                    config=DirectMeConfig(
                        run_dir=str(graph_json.parent),
                        mapping=MappingConfig(reanchor_chunks=False, max_per_frame_jump_m=args.max_per_frame_jump_m),
                    ),
                )
                try:
                    for cid, start in enumerate(range(0, len(frames), chunk)):
                        engine.process_chunk(frames[start:start + chunk], chunk_id=cid)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    break
                except torch.OutOfMemoryError as exc:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    shutil.rmtree(graph_json.parent, ignore_errors=True)
                    if args.oom_policy == "abort" or chunk <= 25:
                        raise
                    print(f"[scal3r] {uid}: OOM at chunk={chunk} ({exc}); retrying with chunk={chunk // 2}", flush=True)
                    chunk = max(1, chunk // 2)
            seconds = time.time() - t0
            telemetry = engine.graph.metadata.get("drift_telemetry", {}) if engine.graph else {}
            sidecar = {
                "uid": uid,
                "n_frames": len(frames),
                "max_per_frame_jump_m": args.max_per_frame_jump_m,
                "cuts_after_frames": cut_after,
                "raw_path_length_m": float(np.linalg.norm(np.diff(raw_centers, axis=0), axis=1).sum()),
                "world_path_length_m": float(np.linalg.norm(np.diff(world_centers, axis=0), axis=1).sum()),
                "block_scale_min": float(min(index.scales)),
                "block_scale_max": float(max(index.scales)),
                "block_scales": [round(s, 4) for s in index.scales],
                "unit": unit,
                "metres_per_unit": float(np.median(metres_per_unit)) if isinstance(metres_per_unit, list) else metres_per_unit,
                "chunks_rejected": telemetry.get("rejected_chunks", []),
                "build_seconds": round(seconds),
                "max_chunk_frames": chunk,
            }
            graph_json.parent.mkdir(parents=True, exist_ok=True)
            (graph_json.parent / "scal3r_segments.json").write_text(json.dumps(sidecar, indent=1))
            done_file.write_text(
                f"{time.strftime('%Y-%m-%d %H:%M:%S')} frames={len(frames)} cuts={len(cut_after)} "
                f"chunk={chunk} {seconds:.0f}s\n"
            )
            n_ok += 1
            print(f"[scal3r] {uid} done in {seconds:.0f} s: {len(engine.graph.nodes)} nodes, "
                  f"{len(cut_after)} cut(s), graph {graph_json}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one video must not stop the batch
            n_fail += 1
            shutil.rmtree(graph_json.parent, ignore_errors=True)
            print(f"[scal3r] {uid}: FAILED: {exc!r}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[scal3r] ALL DONE: {n_ok} built, {n_skip} skipped, {n_fail} failed", flush=True)
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
