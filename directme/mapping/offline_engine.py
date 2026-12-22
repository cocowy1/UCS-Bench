"""Offline asynchronous mapping engine.

Phase-1 of DirectMe: consume a stream of frames in fixed-time chunks and
incrementally maintain the scene graph memory.

Robustness upgrades:
  * Skips chunks rejected by :class:`ChunkPosePropagator` (NaN / bad rotation /
    excessive jump) without polluting the world frame.
  * Honors per-frame ``pose_confidence`` from the perception backend.
  * Periodically runs place induction to keep object↔place edges fresh.
  * Places every chunk after the first on the frames it shares with the chunk
    before (``mapping.chunk_overlap_frames``), so that it continues the stream
    in its frame and its unit; see :mod:`directme.geometry.chunk_alignment`.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Iterable
from typing import Any

import numpy as np

from directme.config import DirectMeConfig
from directme.geometry.chunk_alignment import SharedFrame
from directme.geometry.poses import SE3
from directme.geometry.unprojection import intrinsics_in_image_pixels, unproject_bbox_center, unproject_mask_centroid
from directme.mapping.pose_propagation import ChunkPosePropagator, PosePropagationResult
from directme.retrieval.pose_lookup import pose_record_from_se3
from directme.mapping.place_induction import induce_places
from directme.mapping.scene_graph import SceneGraph
from directme.perception.base import (
    ChunkPerception,
    FramePerception,
    ObjectObservation,
    PerceptionBackend,
    VideoFrame,
)
from directme.storage.json_store import JsonSceneGraphStore


@dataclass
class MappingEvent:
    chunk_id: int
    frame_index: int
    node_id: str
    action: str
    label: str
    p_world: list[float]


@dataclass
class ChunkReport:
    chunk_id: int
    accepted: bool
    rejection_reason: str | None
    n_events: int


@dataclass
class _TailFrame:
    """A frame of the latest accepted chunk, kept for the next chunk to see again."""

    frame: VideoFrame
    world_pose: SE3
    depth: np.ndarray | None = None
    intrinsics: np.ndarray | None = None
    image_to_depth: np.ndarray | None = None


@dataclass
class OfflineMappingEngine:
    backend: PerceptionBackend
    config: DirectMeConfig = field(default_factory=DirectMeConfig)
    graph: SceneGraph | None = None
    store: Any | None = None  # any object exposing .save(graph)
    place_induction_every_n_chunks: int = 1
    chunk_reports: list[ChunkReport] = field(default_factory=list)

    def __post_init__(self) -> None:
        from directme.mapping.voxel_map import VoxelMap
        size = self.config.mapping.voxel_size_m
        self.voxel_map = VoxelMap(size) if size else None
        if self.graph is None:
            self.graph = SceneGraph(
                reference_frame=self.config.world.reference_frame,
                merge_threshold_m=self.config.mapping.merge_threshold_m,
                max_observations_per_node=self.config.mapping.max_observations_per_node,
                keyframes_per_node=self.config.mapping.keyframes_per_node,
                dynamic_update_alpha=self.config.mapping.dynamic_update_alpha,
                static_update_alpha=self.config.mapping.static_update_alpha,
                motion_overwrite_threshold_m=self.config.mapping.motion_overwrite_threshold_m,
                color_histogram_min_similarity=self.config.mapping.color_histogram_min_similarity,
                semantic_embedding_min_similarity=self.config.mapping.semantic_embedding_min_similarity,
                track_match_max_gap_frames=self.config.mapping.track_match_max_gap_frames,
                track_match_max_jump_m=self.config.mapping.track_match_max_jump_m,
                reject_disjoint_tracks=self.config.mapping.reject_disjoint_tracks,
            )
        # Construct the pose propagator with user-defined drift thresholds.  The
        # defaults on ChunkPosePropagator mirror those in MappingConfig,
        # so passing them explicitly makes the behaviour transparent and
        # configurable from YAML.
        if self.voxel_map is not None:
            self.graph.max_observations_per_node = 0
        self.pose_propagator = ChunkPosePropagator(
            max_per_frame_jump_m=self.config.mapping.max_per_frame_jump_m,
            drift_warning_translation_m=self.config.mapping.drift_warning_translation_m,
            drift_warning_rejection_ratio=self.config.mapping.drift_warning_rejection_ratio,
            drift_warning_rotation_deg=self.config.mapping.drift_warning_rotation_deg,
            reanchor_chunks=self.config.mapping.reanchor_chunks,
        )
        if self.store is None:
            run_dir = Path(self.config.run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
            backend = self.config.storage.backend.lower()
            if backend == "json":
                self.store = JsonSceneGraphStore(run_dir / self.config.storage.json_filename)
            elif backend == "sqlite":
                # Lazy import keeps json-only deployments free of sqlite_store's
                # numpy import path side effects (and prevents accidental coupling).
                from directme.storage.sqlite_store import SqliteSceneGraphStore
                self.store = SqliteSceneGraphStore(run_dir / self.config.storage.sqlite_filename)
            else:
                raise ValueError(
                    f"Unknown storage.backend {backend!r}; expected 'json' or 'sqlite'."
                )
        self._chunk_counter = 0
        # The last ``mapping.chunk_overlap_frames`` frames of the latest accepted chunk, kept for
        # the next chunk to infer again; ``_last_accepted`` is a chunk's frames with their world poses.
        self._shared_tail: list[_TailFrame] = []
        self._last_accepted: list[tuple[FramePerception, SE3]] = []
        self._warned_overlap_order = False
        if self.config.mapping.seam_pnp not in ("off", "gated", "always"):
            raise ValueError("seam_pnp must be off, gated or always")

    @property
    def committed_frames(self):
        """Read only between commits, including the depth grid and world pose."""
        return tuple(self._last_accepted)

    @property
    def committed_scale(self):
        if not self._last_accepted:
            raise ValueError("No committed depth frames")
        return self._last_scale

    def _chunk_frames(self, frames: Iterable[VideoFrame], chunk_size: int) -> Iterable[list[VideoFrame]]:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        chunk: list[VideoFrame] = []
        for frame in frames:
            chunk.append(frame)
            if len(chunk) >= chunk_size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk

    def process_frames(self, frames: Iterable[VideoFrame], chunk_size: int | None = None) -> list[MappingEvent]:
        """Process a frame iterable in fixed-size offline-incremental chunks.

        ``frames`` may be a generator produced by video decoding; the method no
        longer requires materializing the whole video before perception starts.
        A ``chunk_size`` of 60 means the backend is called once per 60 sampled
        frames, with a shorter final chunk if needed.
        """
        chunk_size = chunk_size or self.config.stream.chunk_size_frames
        events: list[MappingEvent] = []
        self._shared_tail = []  # a new stream shares nothing with the one before
        for chunk_id, chunk in enumerate(self._chunk_frames(frames, chunk_size)):
            events.extend(self.process_chunk(chunk, chunk_id=chunk_id))
        finalizer = getattr(self.backend, "finalize", None)
        if callable(finalizer):
            finalizer()
        return events

    def process_chunk(self, frames: list[VideoFrame], chunk_id: int) -> list[MappingEvent]:
        assert self.graph is not None
        assert self.store is not None

        frames = self.prepare_frames(frames)
        shared = self._frames_to_share(frames)
        if shared:
            perception = self.backend.process_chunk(frames=frames, chunk_id=chunk_id, overlap_frames=shared)
        else:
            perception = self.backend.process_chunk(frames=frames, chunk_id=chunk_id)
        return self.commit_perception(frames, chunk_id, shared, perception)

    def prepare_frames(self, frames):
        if not self.config.mapping.valid_region_mask:
            return frames
        from directme.geometry.valid_region_mask import prepare_frame
        return [prepare_frame(frame) for frame in frames]

    def commit_perception(self, frames, chunk_id, shared, perception):
        """Fuse a prepared observation without rerunning detection or tracking."""
        retry = getattr(self.backend, "retry_geometry", None)
        backup = deepcopy(self.pose_propagator) if self.config.mapping.retry_geometry and retry else None
        events, report = self._fuse_chunk(perception, n_shared=len(shared))
        first_reason = report.rejection_reason
        retried = False
        if backup is not None and (first_reason or "").startswith("translation_jump_"):
            candidate = retry(perception, len(shared))
            if candidate is not None:
                # A rejected pass has not mutated the graph, tail or tracker.
                self.pose_propagator = backup
                retried = True
                perception = candidate
                events, report = self._fuse_chunk(perception, n_shared=len(shared))
        quality = dict(chunk=chunk_id, requested=len(frames), accepted=len(self._last_accepted),
                       overlap=len(shared), retried=retried, original_error=first_reason,
                       error=report.rejection_reason, events=len(events),
                       scale=self._last_scale if report.accepted else None)
        if self.config.mapping.valid_region_mask:
            quality["valid_region_mask"] = True
            quality["masked_depth_pixels"] = sum(
                fp.frame.metadata.get("masked_depth_pixels", 0) for fp, _ in self._last_accepted)
        if self._seam_report:
            quality["reprojection"] = self._seam_report
        if frames:
            quality.update(first=frames[0].index, last=frames[-1].index)
        self.graph.metadata.setdefault("mapping_quality", []).append(quality)
        self.chunk_reports.append(report)

        # Record the per-chunk ego pose for trajectory memory. This is the
        # last accepted T_world_from_camera within this chunk; combined with
        # the chunk's median timestamp and its dominant scene_tag, it forms a
        # cheap "ego_pose_timeline" + "place_visit_timeline" that downstream
        # trajectory queries can read without re-running perception.
        if report.accepted and perception.frames:
            self._update_ego_timeline(perception)

        if report.accepted:
            self._chunk_counter += 1
            if self._chunk_counter % self.place_induction_every_n_chunks == 0:
                induce_places(
                    self.graph,
                    radius_m=self.config.mapping.place_radius_m,
                    min_members=self.config.mapping.place_min_members,
                )
                self.graph.build_edges(
                    k=self.config.mapping.nearest_edge_k,
                    max_distance_m=self.config.mapping.nearest_edge_max_distance_m,
                )

        # Mark every node touched by this chunk as dirty so the SQLite store
        # picks them up incrementally. (The store also auto-detects newly
        # created and deleted node_ids defensively, but explicit mark_dirty()
        # is what flags *in-place updates* — e.g. EMA position refinement of
        # an already-known node — for re-persistence.)
        if hasattr(self.store, "mark_dirty"):
            touched_ids = {ev.node_id for ev in events}
            if touched_ids:
                self.store.mark_dirty(touched_ids)

        # v0.4: write pose-drift telemetry into graph.metadata so downstream
        # consumers (trajectory evaluator, viz, user) can flag suspicious
        # portions of the trajectory. We do NOT correct drift here — that
        # would require loop closure and is intentionally out of scope.
        self.graph.metadata["drift_telemetry"] = self.pose_propagator.drift_telemetry()

        self.store.save(self.graph)
        return events

    def _update_ego_timeline(self, perception: ChunkPerception) -> None:
        """Append per-frame (timestamp, T_world_from_camera, scene_tag) entries."""
        assert self.graph is not None
        accepted = self._last_accepted

        ego_pose_timeline = self.graph.metadata.setdefault("ego_pose_timeline", [])
        place_visit_timeline = self.graph.metadata.setdefault("place_visit_timeline", [])

        for fp, pose in accepted:
            scene_tag = fp.scene_tag
            ego_pose_timeline.append(
                pose_record_from_se3(
                    pose,
                    timestamp=fp.frame.timestamp,
                    chunk_id=perception.chunk_id,
                    frame_index=fp.frame.index,
                    scene_tag=scene_tag,
                )
            )
            if "valid_region_xyxy" in fp.frame.metadata:
                ego_pose_timeline[-1]["valid_region_xyxy"] = fp.frame.metadata["valid_region_xyxy"]
            if fp.intrinsics is not None:
                k = np.asarray(fp.intrinsics, dtype=float)
                if fp.image_to_depth is not None:
                    k = intrinsics_in_image_pixels(k, fp.image_to_depth)
                ego_pose_timeline[-1]["intrinsics_image_px"] = k.tolist()
                if fp.frame.metadata.get("image_size"):
                    ego_pose_timeline[-1]["image_size"] = list(fp.frame.metadata["image_size"])
            # Compress visits: only append when the scene_tag changes.
            if scene_tag is not None:
                if not place_visit_timeline or place_visit_timeline[-1].get("scene_tag") != scene_tag:
                    place_visit_timeline.append(
                        {
                            "chunk_id": perception.chunk_id,
                            "frame_index": fp.frame.index,
                            "timestamp": fp.frame.timestamp,
                            "scene_tag": scene_tag,
                        }
                    )

    def _frames_to_share(self, frames: list[VideoFrame]) -> list[VideoFrame]:
        """The frames the chunk shares with the latest accepted chunk, for the backend to infer again.

        Nothing when the backend cannot see a frame twice
        (``sees_overlap_frames``), or when the chunk does not come after those
        frames (another stream, or frames going back).
        """
        if not frames or not self._shared_tail or not getattr(self.backend, "sees_overlap_frames", False):
            return []
        if not self.pose_propagator.reanchor_chunks:
            return []  # the poses are the world poses already: there is nothing to place
        if self._shared_tail[-1].frame.index >= frames[0].index:
            return []
        return [tail.frame for tail in self._shared_tail]

    def _shared_frames(self, perception: ChunkPerception) -> tuple[list[SharedFrame], set[int]]:
        """The shared frames with the backend's new estimate of each, and the indices of all of them.

        The backend returns the shared frames first, in the order they were
        given; when it does not, the chunk is placed as if it shared nothing
        and the frames are still left out of the mapping (they were mapped
        with the chunk before).
        """
        tail = self._shared_tail
        indices = {t.frame.index for t in tail}
        head = perception.frames[: len(tail)]
        if [fp.frame.index for fp in head] != [t.frame.index for t in tail]:
            if not self._warned_overlap_order:
                print(
                    "[mapping] the backend did not return the overlap frames first, in order; "
                    "chunk is pinned on one pose instead",
                    flush=True,
                )
                self._warned_overlap_order = True
            return [], indices
        return [
            SharedFrame(
                world_pose=t.world_pose, local_pose=fp.local_pose, world_depth=t.depth, local_depth=fp.depth,
                previous_focal=t.frame.metadata.get("da3_focal"),
                current_focal=fp.frame.metadata.get("da3_focal"),
                metric_scale=fp.frame.metadata.get("da3_metric_scale"),
            )
            for t, fp in zip(tail, head)
        ], indices

    def _fuse_chunk(
        self, perception: ChunkPerception, n_shared: int = 0
    ) -> tuple[list[MappingEvent], ChunkReport]:
        assert self.graph is not None
        if self.config.mapping.valid_region_mask:
            from directme.geometry.valid_region_mask import mask_perception
            perception = ChunkPerception(perception.chunk_id, [mask_perception(fp) for fp in perception.frames])
        shared, shared_indices = self._shared_frames(perception) if n_shared else ([], set())
        if shared and not self.pose_propagator.reanchor_chunks:
            shared = []  # the poses are the world poses already (a whole-stream result)
        local_poses = [fp.local_pose for fp in perception.frames]
        self._seam_report = {}
        mode = self.config.mapping.seam_pnp

        def refine_first(first):
            from directme.geometry.reprojection import correct_seam
            return correct_seam(self._shared_tail[-1], perception.frames[n_shared], first,
                                mode, self._seam_report, self.config.mapping.max_per_frame_jump_m)

        pose_result: PosePropagationResult = self.pose_propagator.propagate(
            perception.chunk_id, local_poses, shared=shared,
            refine_first=refine_first if mode != "off" else None,
            consecutive=bool(shared and len(perception.frames) > n_shared
                             and perception.frames[n_shared].frame.index == self._shared_tail[-1].frame.index + 1),
        )
        if not pose_result.accepted:
            self._last_accepted = []
            return [], ChunkReport(
                chunk_id=perception.chunk_id,
                accepted=False,
                rejection_reason=pose_result.rejection_reason,
                n_events=0,
            )

        # The world poses cover the frames after the shared ones; those were mapped with the chunk before.
        self._last_accepted = [
            (fp, pose)
            for fp, pose in zip(perception.frames[len(shared):], pose_result.world_poses)
            if fp.frame.index not in shared_indices
        ]
        events: list[MappingEvent] = []
        n_unlocalized = 0
        scale = pose_result.scale
        self._last_scale = scale
        for frame_perception, world_pose in self._last_accepted:
            pose_conf = float(frame_perception.frame.metadata.get("pose_confidence", 1.0))
            fusion = self.voxel_map
            index = frame_perception.frame.index
            if fusion is not None:
                fusion.integrate(frame_perception, world_pose, scale, pose_conf, self.graph)
            for obj in frame_perception.objects:
                p_cam = self._object_camera_point(obj, frame_perception)
                if p_cam is not None and scale != 1.0:
                    p_cam = p_cam * scale  # the chunk's depth unit is not the stream's
                if p_cam is None or not np.all(np.isfinite(p_cam)):
                    # No depth/intrinsics, an empty depth window, or a box that
                    # does not fit the depth grid. Counted and reported below
                    # instead of being localized at some unrelated pixel.
                    n_unlocalized += 1
                    continue
                p_world = world_pose.transform_points(p_cam)
                moved = fusion.motion_candidate(self.graph, obj, p_world, index) if fusion else None
                node, action = self.graph.upsert_object(
                    label=obj.label,
                    p_world=p_world,
                    p_cam=p_cam,
                    timestamp=frame_perception.frame.timestamp,
                    frame_index=frame_perception.frame.index,
                    track_id=obj.track_id,
                    attributes=dict(obj.attributes, is_movable=True) if moved else obj.attributes,
                    confidence=obj.score,
                    pose_confidence=pose_conf,
                    keyframe_path=obj.keyframe_path or frame_perception.frame.image_path,
                    bbox_xyxy=obj.bbox_xyxy,
                    mask_score=getattr(obj, "mask_score", None),
                )
                if node is moved:
                    node.spatial_absolute["p_world"] = p_world.tolist()
                    node.attributes.update(is_movable=True, last_motion_frame=index)
                events.append(
                    MappingEvent(
                        chunk_id=perception.chunk_id,
                        frame_index=frame_perception.frame.index,
                        node_id=node.node_id,
                        action=action,
                        label=obj.label,
                        p_world=np.asarray(p_world, dtype=float).tolist(),
                    )
                )
            if fusion is not None:
                fusion.finish_frame(self.graph, index)
        if n_unlocalized:
            print(
                f"[mapping] chunk {perception.chunk_id}: {n_unlocalized} detection(s) could not be "
                "localized (no depth/intrinsics, empty depth window, or box outside the depth map)",
                flush=True,
            )
        # A question may flush just one new frame. Keep the rolling tail of
        # accepted geometry in map units, never retrack those older frames.
        n_tail = max(0, int(self.config.mapping.chunk_overlap_frames))
        tail = self._shared_tail if shared else []
        if tail and self._last_accepted and tail[-1].frame.index + 1 != self._last_accepted[0][0].frame.index:
            tail = []
        new_tail = [
            _TailFrame(frame=fp.frame, world_pose=pose, intrinsics=fp.intrinsics,
                       image_to_depth=fp.image_to_depth,
                       depth=None if fp.depth is None else fp.depth * scale)
            for fp, pose in self._last_accepted[-n_tail:]
        ] if n_tail else []
        self._shared_tail = (tail + new_tail)[-n_tail:] if n_tail else []
        self._record_geometry(perception.chunk_id)
        return events, ChunkReport(
            chunk_id=perception.chunk_id,
            accepted=True,
            rejection_reason=None,
            n_events=len(events),
        )

    def _record_geometry(self, chunk_id: int) -> None:
        """Persist the pixel grids and intrinsics used for unprojection.

        Stored under ``graph.metadata["geometry"][chunk_id]`` so downstream
        tools (e.g. the scene-graph inspector) can reproject the saved points
        with the real intrinsics instead of assuming a field of view.
        """
        assert self.graph is not None
        intrinsics_seen: list[np.ndarray] = []
        for fp, _pose in self._last_accepted:
            if fp.depth is None or fp.intrinsics is None:
                continue
            k = np.asarray(fp.intrinsics, dtype=float)
            if fp.image_to_depth is not None:
                k = intrinsics_in_image_pixels(k, fp.image_to_depth)
            intrinsics_seen.append(k)
            if len(intrinsics_seen) == 1:
                self.graph.metadata.setdefault("geometry", {})[str(chunk_id)] = {
                    "image_size": fp.frame.metadata.get("image_size"),
                    "depth_size": [int(fp.depth.shape[1]), int(fp.depth.shape[0])],
                    "image_to_depth": None if fp.image_to_depth is None else np.asarray(fp.image_to_depth).tolist(),
                }
        if intrinsics_seen:
            self.graph.metadata["geometry"][str(chunk_id)]["intrinsics_image_px"] = np.median(
                np.stack(intrinsics_seen), axis=0
            ).tolist()

    @staticmethod
    def _object_camera_point(obj: ObjectObservation, fp: FramePerception) -> np.ndarray | None:
        if obj.p_cam is not None:
            return np.asarray(obj.p_cam, dtype=float).reshape(3)
        if fp.depth is not None and fp.intrinsics is not None:
            # fp.depth / fp.intrinsics live on the depth backend's pixel grid,
            # obj.mask / obj.bbox_xyxy in image pixels; image_to_depth reconciles them.
            if obj.mask is not None:
                try:
                    return unproject_mask_centroid(obj.mask, fp.depth, fp.intrinsics, image_to_depth=fp.image_to_depth)
                except ValueError:
                    pass
            if obj.bbox_xyxy is not None:
                try:
                    return unproject_bbox_center(obj.bbox_xyxy, fp.depth, fp.intrinsics, image_to_depth=fp.image_to_depth)
                except ValueError:
                    return None
        return None
