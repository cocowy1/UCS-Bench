"""Composed real perception backend: DA3 + YOLO-World + SAM 2 + tracking.

Implements :class:`PerceptionBackend` end-to-end on real images. Heavy deps are
imported lazily through the individual adapters, so importing this module is
cheap when the adapters are not actually instantiated.
"""

from __future__ import annotations

import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from directme.geometry.poses import SE3
from directme.geometry.unprojection import resize_image_to_depth
from directme.perception.adapters.depth_anything3 import DepthAnything3Adapter
from directme.perception.adapters.open_vocab_tracking import (
    Detection,
    OpenVocabularyTrackingAdapter,
)
from directme.perception.adapters.scene_classifier import (
    SceneClassifier,
    RuleBasedSceneClassifier,
    create_scene_classifier,
)
from directme.perception.base import (
    ChunkPerception,
    FramePerception,
    ObjectObservation,
    PerceptionBackend,
    VideoFrame,
)
from directme.perception.color_attributes import dominant_hsv_color, hsv_histogram_from_image_mask


def _load_image_rgb(path: str) -> np.ndarray:
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "ComposedRealBackend requires `opencv-python`. "
            "Install with `pip install directme[video]`."
        ) from exc
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _resolve_image_to_depth(
    depth_out: Any,
    depth: Any,
    image_hw: tuple[int, int],
    depth_backend: str,
) -> np.ndarray | None:
    """Pixel mapping between the detector image and the depth grid.

    Adapters that run depth on a down-scaled frame provide it; DA3 resizes the
    whole image, so its mapping can also be derived from the shapes. A
    mismatch we cannot account for is an error, never silently wrong geometry.
    """
    mapping = getattr(depth_out, "image_to_depth", None)
    if mapping is not None:
        return mapping
    if depth is None or tuple(int(v) for v in depth.shape[:2]) == image_hw:
        return None
    if depth_backend == "da3":
        return resize_image_to_depth((image_hw[1], image_hw[0]), (int(depth.shape[1]), int(depth.shape[0])))
    raise ValueError(
        f"{depth_backend} depth map {tuple(depth.shape[:2])} does not match the image "
        f"{image_hw} and the adapter provided no image_to_depth mapping"
    )


def _image_hw(path: str) -> tuple[int, int]:
    """``(height, width)`` of an image file, from its header."""
    from PIL import Image

    with Image.open(path) as im:
        return int(im.size[1]), int(im.size[0])


def _release_cuda_cache(*, full: bool = False) -> None:
    """Hand cached CUDA memory back so GPU co-tenants can use it.

    ``full`` also runs a garbage collector pass first — worth it right after a
    depth forward (detaches prediction objects caught in reference cycles),
    far too slow to do per frame on large graphs.
    """
    try:
        import torch

        if full:
            import gc

            gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _report_depth_memory(chunk_id: int, n_frames: int) -> None:
    """Log the depth/pose forward's GPU footprint (one line per chunk)."""
    try:
        import torch

        if torch.cuda.is_available():
            print(
                f"[depth] chunk {chunk_id}: {n_frames} frames, peak "
                f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB allocated, GPU free {_gpu_free_gb():.1f} GB "
                f"[{time.strftime('%H:%M:%S')}]", flush=True,
            )
    except Exception:
        pass


def _gpu_free_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.mem_get_info()[0] / 2 ** 30
    except Exception:
        pass
    return float("nan")


def _report_frame_phase(chunk_id: int, n_frames: int, seconds: float) -> None:
    """One line per chunk: how long the per-frame phase took and what is still held."""
    try:
        import torch

        if torch.cuda.is_available():
            print(
                f"[frames] chunk {chunk_id}: {n_frames} frames in {seconds:.0f}s "
                f"({seconds / max(n_frames, 1):.2f} s/frame), now allocated "
                f"{torch.cuda.memory_allocated() / 2 ** 30:.1f} GB, GPU free {_gpu_free_gb():.1f} GB "
                f"[{time.strftime('%H:%M:%S')}]", flush=True,
            )
    except Exception:
        pass


@lru_cache(maxsize=None)
def _gpu_lock_key() -> str:
    """Identity of the GPU this process runs on, as far as the lock is concerned.

    ``ultralytics.select_device`` rewrites ``os.environ["CUDA_VISIBLE_DEVICES"]``
    when a YOLO model is built ("cuda" becomes "0") — after CUDA itself has
    already picked the device, so the process stays on its GPU but the live
    variable now lies. An explicit ``DIRECTME_GPU_LOCK_KEY`` wins; otherwise the
    environment the process was *started* with is read back from
    ``/proc/self/environ``, which cannot be rewritten.
    """
    explicit = os.environ.get("DIRECTME_GPU_LOCK_KEY")
    if explicit:
        return explicit.replace(",", "_")
    try:
        with open("/proc/self/environ", "rb") as fh:
            for item in fh.read().split(b"\0"):
                if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                    return item.split(b"=", 1)[1].decode().replace(",", "_") or "default"
    except OSError:
        pass
    return (os.environ.get("CUDA_VISIBLE_DEVICES") or "default").replace(",", "_")


def _gpu_sync_paths() -> tuple[Path, Path]:
    """``(lock, busy)`` files through which the lanes sharing a GPU coordinate."""
    base = Path(tempfile.gettempdir()) / f"directme_depth_infer_{_gpu_lock_key()}"
    return base.with_suffix(".lock"), base.with_suffix(".busy")


@contextmanager
def _gpu_depth_lock():
    """Give the depth/pose inference exclusive use of the GPU it runs on.

    DA3's joint multi-view forward over a 300-frame chunk peaks around 40 GB,
    whereas the per-frame detection phase that follows needs only a few GB, so
    several build processes can share an 80 GB GPU. Two mechanisms keep them
    from slowing each other down: an advisory ``flock`` (released automatically
    when a process dies) so that at most one forward runs per GPU, and a
    ``.busy`` flag that makes the other lanes pause their per-frame GPU work
    (:func:`_wait_while_depth_forward_runs`) — a forward time-sliced against
    three streams of small kernels takes several times longer and then holds
    everybody up at the lock. Scheduling only; outputs are unaffected.
    """
    lock_path, busy_path = _gpu_sync_paths()
    try:
        import fcntl
    except ImportError:  # non-POSIX: no locking; do not oversubscribe such a GPU
        yield
        return
    with open(lock_path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        busy_path.touch()
        try:
            yield
        finally:
            busy_path.unlink(missing_ok=True)  # before the unlock: flag => lock held
            fcntl.flock(handle, fcntl.LOCK_UN)


def _wait_while_depth_forward_runs(poll_s: float = 0.25) -> None:
    """Pause per-frame GPU work while a depth forward runs on this GPU.

    A ``.busy`` flag without a held lock is the debris of a crashed forward and
    is removed, so a dead process can never stall the other lanes for good.
    """
    lock_path, busy_path = _gpu_sync_paths()
    if not busy_path.exists():
        return
    try:
        import fcntl
    except ImportError:
        return
    while busy_path.exists():
        with open(lock_path, "a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                running = True  # the lock is held: a forward really is running
            else:
                running = False
                fcntl.flock(handle, fcntl.LOCK_UN)
        if not running:
            busy_path.unlink(missing_ok=True)
            return
        time.sleep(poll_s)


@dataclass
class ComposedRealBackend(PerceptionBackend):
    """A real :class:`PerceptionBackend` that runs DA3 + open-vocab tracking.

    Args:
        depth: a :class:`DepthAnything3Adapter` instance.
        tracker: an :class:`OpenVocabularyTrackingAdapter` instance configured
            with a YOLO-World detector and (optionally) a SAM 2 mask refiner.
        min_pose_confidence: chunks below this mean DA3 confidence are kept
            but flagged with ``low_confidence=True`` in metadata so the
            mapping engine can downweight them.
    """

    depth: DepthAnything3Adapter
    tracker: OpenVocabularyTrackingAdapter
    min_pose_confidence: float = 0.30
    color_hist_bins: int = 12

    # Scene classifier used to infer coarse room/landmark tags. Default to
    # rule-based classifier. Users may set this attribute to a different
    # implementation (e.g. QwenSceneClassifier) prior to processing. This
    # attribute must be defined before methods, hence declared here.
    scene_classifier: SceneClassifier = field(
        default_factory=RuleBasedSceneClassifier
    )

    def process_chunk(self, frames: list[VideoFrame], chunk_id: int) -> ChunkPerception:
        if not frames:
            return ChunkPerception(chunk_id=chunk_id, frames=[])

        image_paths = [f.image_path for f in frames if f.image_path]
        if len(image_paths) != len(frames):
            raise ValueError("ComposedRealBackend requires every VideoFrame to have image_path set")

        da3_outputs = self.depth.infer(image_paths)

        outputs: list[FramePerception] = []
        for frame, da3 in zip(frames, da3_outputs):
            image = _load_image_rgb(frame.image_path)  # type: ignore[arg-type]
            detections = self.tracker.step(frame_index=frame.index, image=image)

            objects: list[ObjectObservation] = []
            for det in detections:
                attrs: dict[str, Any] = {}
                if det.mask is not None:
                    attrs["color_hsv_histogram"] = hsv_histogram_from_image_mask(
                        image, det.mask, bins=self.color_hist_bins
                    )
                    attrs["color"] = dominant_hsv_color(image, det.mask)
                objects.append(
                    ObjectObservation(
                        label=det.label,
                        track_id=det.track_id,
                        score=det.score,
                        bbox_xyxy=det.bbox_xyxy,
                        mask=det.mask,
                        attributes=attrs,
                        keyframe_path=frame.image_path,
                        mask_score=getattr(det, "mask_score", None),
                    )
                )

            # Infer a coarse scene tag from detected object labels. If the
            # classifier supports using the full image (e.g. QwenSceneClassifier),
            # pass the image as well. If an error occurs (e.g. missing heavy
            # dependencies), fall back to a rule-based classifier. Note: even if
            # there are no detections, we still pass an empty label list to the
            # classifier; some implementations may use the image alone.
            try:
                scene_tag = self.scene_classifier(image, [det.label for det in detections])
            except Exception:
                fallback = RuleBasedSceneClassifier()
                scene_tag = fallback(image, [det.label for det in detections])

            metadata = {
                "pose_confidence": da3.pose_confidence,
                "low_confidence": da3.pose_confidence < self.min_pose_confidence,
                "image_size": [int(image.shape[1]), int(image.shape[0])],
            }
            fp = FramePerception(
                frame=VideoFrame(
                    index=frame.index,
                    timestamp=frame.timestamp,
                    image_path=frame.image_path,
                    image=None,  # not retained to save memory
                    metadata={**frame.metadata, **metadata},
                ),
                local_pose=da3.pose_local,
                intrinsics=da3.intrinsics,
                depth=da3.depth,
                objects=objects,
                scene_tag=scene_tag,
                image_to_depth=_resolve_image_to_depth(da3, da3.depth, image.shape[:2], "da3"),
            )
            outputs.append(fp)

        return ChunkPerception(chunk_id=chunk_id, frames=outputs)





@dataclass
class UnifiedPerceptionBackend(PerceptionBackend):
    """Unified perception backend: DA3/SCAL3R depth-pose + YOLO-World tracking + optional scene tag."""

    depth_backend: str
    depth: Any
    tracker: OpenVocabularyTrackingAdapter
    min_pose_confidence: float = 0.30
    color_hist_bins: int = 12
    enable_scene_tag: bool = True
    scene_classifier: SceneClassifier = field(default_factory=RuleBasedSceneClassifier)

    # ``process_chunk`` takes ``overlap_frames``: frames of the chunk before,
    # inferred again together with this chunk for their depth and pose alone,
    # which is how the mapping engine places the chunk on the stream.
    sees_overlap_frames = True

    def _infer_depth(self, frames: list[VideoFrame], image_paths: list[str], chunk_id: int) -> list[Any]:
        """Depth/pose inference under the GPU lock, retried a few times on OOM.

        A lane sharing the GPU may still be releasing its own forward's memory
        when we take the lock; waiting a little beats aborting the video. Every
        attempt takes and releases the lock on its own so the waits do not stall
        the other lanes, and the caught exception is not kept alive — its
        traceback would pin the failed forward's tensors in GPU memory.
        """
        import torch

        for attempt in range(6):
            with _gpu_depth_lock():
                try:
                    depth_outputs = self._call_depth_infer(frames, image_paths, chunk_id)
                except torch.OutOfMemoryError:
                    _release_cuda_cache(full=True)
                    if attempt == 5:
                        raise
                    problem = "out of memory during the depth forward"
                else:
                    _report_depth_memory(chunk_id, len(frames))
                    _release_cuda_cache(full=True)
                    return depth_outputs
            wait_s = 30 * (attempt + 1)
            print(f"[depth] chunk {chunk_id}: {problem}; retry {attempt + 1}/5 in {wait_s}s", flush=True)
            time.sleep(wait_s)
        raise RuntimeError("unreachable")

    def _call_depth_infer(self, frames: list[VideoFrame], image_paths: list[str], chunk_id: int) -> list[Any]:
        if self.depth_backend == "da3":
            return self.depth.infer(image_paths)
        if self.depth_backend == "scal3r":
            if hasattr(self.depth, "infer_frames"):
                return self.depth.infer_frames(frames, chunk_id=chunk_id)
            if hasattr(self.depth, "infer"):
                return self.depth.infer(frames)
            if hasattr(self.depth, "process_chunk"):
                return self.depth.process_chunk(frames, chunk_id=chunk_id).frames
            raise TypeError(
                "SCAL3R depth adapter must provide infer_frames(), infer(), or process_chunk()"
            )
        raise ValueError(f"Unknown depth_backend={self.depth_backend}; use da3 or scal3r")

    def _geometry(self, depth_out: Any) -> tuple[Any, Any, SE3, float]:
        """``(depth, intrinsics, local pose, pose confidence)`` of one depth backend output."""
        # DA3Output: depth / intrinsics / pose_local / pose_confidence
        # SCAL3R FramePerception: depth / intrinsics / local_pose
        return (
            depth_out.depth,
            depth_out.intrinsics,
            depth_out.pose_local if hasattr(depth_out, "pose_local") else depth_out.local_pose,
            float(getattr(depth_out, "pose_confidence", 1.0)),
        )

    def _da3_checks(self, out):
        if self.depth_backend != "da3" or out.depth is None or out.intrinsics is None:
            return {}
        h, w = out.depth.shape[:2]
        k = np.asarray(out.intrinsics)
        return {"da3_focal": (float(k[0, 0]) / w, float(k[1, 1]) / h),
                "da3_metric_scale": getattr(out, "metric_scale_hint", None)}

    def _shared_frame(self, frame: VideoFrame, depth_out: Any) -> FramePerception:
        """A frame of the chunk before, with its geometry in this chunk only.

        It was tracked and mapped with the chunk before, so nothing of that is
        done again; the image is not decoded unless the depth adapter left the
        pixel mapping to be derived from the image size.
        """
        depth, intrinsics, local_pose, pose_conf = self._geometry(depth_out)
        image_to_depth = getattr(depth_out, "image_to_depth", None)
        if image_to_depth is None and depth is not None:
            image_to_depth = _resolve_image_to_depth(
                depth_out, depth, _image_hw(frame.image_path), self.depth_backend  # type: ignore[arg-type]
            )
        return FramePerception(
            frame=VideoFrame(
                index=frame.index,
                timestamp=frame.timestamp,
                image_path=frame.image_path,
                image=None,
                metadata={**frame.metadata, **self._da3_checks(depth_out), "pose_confidence": pose_conf},
            ),
            local_pose=local_pose,
            intrinsics=intrinsics,
            depth=depth,
            image_to_depth=image_to_depth,
        )

    def retry_geometry(self, chunk: ChunkPerception, n_shared: int) -> ChunkPerception | None:
        """Retry only depth/pose. The tracker has already consumed the new images."""
        from directme.geometry.chunk_alignment import SharedFrame, align_chunk

        frames = chunk.frames
        if self.depth_backend != "da3" or len(frames) - n_shared < 8:
            return None
        mid = n_shared + (len(frames) - n_shared) // 2

        def infer(items):
            src = [fp.frame for fp in items]
            outputs = self._infer_depth(src, [f.image_path for f in src], chunk.chunk_id)
            result = []
            for old, out in zip(items, outputs, strict=True):
                fp = self._shared_frame(old.frame, out)
                if "valid_region_xyxy" in fp.frame.metadata:
                    from directme.geometry.valid_region_mask import mask_perception
                    fp = mask_perception(fp)
                fp.objects, fp.scene_tag = old.objects, old.scene_tag
                result.append(fp)
            return result

        left, right = infer(frames[:mid]), infer(frames[mid-3:])
        shared = [SharedFrame(a.local_pose, b.local_pose, a.depth, b.depth,
                              a.frame.metadata.get("da3_focal"), b.frame.metadata.get("da3_focal"),
                              b.frame.metadata.get("da3_metric_scale"))
                  for a, b in zip(left[-3:], right[:3])]
        transform, checks = align_chunk(shared)
        if not checks["scale_estimated"]:
            return None
        for fp in right[3:]:
            fp.local_pose = transform.apply(fp.local_pose)
            if fp.depth is not None:
                fp.depth = fp.depth * transform.scale
            # This part is already in the first window's units.
            fp.frame.metadata.pop("da3_metric_scale", None)
        return ChunkPerception(chunk.chunk_id, left + right[3:])

    def process_chunk(
        self, frames: list[VideoFrame], chunk_id: int, overlap_frames: list[VideoFrame] | None = None
    ) -> ChunkPerception:
        """Perceive ``frames``; ``overlap_frames`` come first in the result, with geometry only."""
        shared = list(overlap_frames or [])
        if not frames and not shared:
            return ChunkPerception(chunk_id=chunk_id, frames=[])

        image_paths = [f.image_path for f in shared + list(frames) if f.image_path]
        if len(image_paths) != len(shared) + len(frames):
            raise ValueError("UnifiedPerceptionBackend requires every VideoFrame to have image_path set")

        depth_outputs = self._infer_depth(shared + list(frames), image_paths, chunk_id)
        t_frames = time.time()

        outputs: list[FramePerception] = [self._shared_frame(f, out) for f, out in zip(shared, depth_outputs)]

        for frame_idx, (frame, depth_out) in enumerate(zip(frames, depth_outputs[len(shared):])):
            _wait_while_depth_forward_runs()  # let a co-tenant's depth forward have the GPU
            image = _load_image_rgb(frame.image_path)  # type: ignore[arg-type]
            if frame_idx % 8 == 7:
                _release_cuda_cache()  # keep the per-frame phase's footprint small for GPU co-tenants
            detections = self.tracker.step(frame_index=frame.index, image=image)

            objects: list[ObjectObservation] = []
            for det in detections:
                attrs: dict[str, Any] = {}

                if det.mask is not None:
                    attrs["color_hsv_histogram"] = hsv_histogram_from_image_mask(
                        image, det.mask, bins=self.color_hist_bins
                    )
                    attrs["color"] = dominant_hsv_color(image, det.mask)

                objects.append(
                    ObjectObservation(
                        label=det.label,
                        track_id=det.track_id,
                        score=det.score,
                        bbox_xyxy=det.bbox_xyxy,
                        mask=det.mask,
                        attributes=attrs,
                        keyframe_path=frame.image_path,
                        mask_score=getattr(det, "mask_score", None),
                    )
                )

            if self.enable_scene_tag:
                try:
                    scene_tag = self.scene_classifier(
                        image,
                        [det.label for det in detections],
                    )
                except Exception:
                    scene_tag = RuleBasedSceneClassifier()(
                        image,
                        [det.label for det in detections],
                    )
            else:
                scene_tag = None

            depth, intrinsics, local_pose, pose_conf = self._geometry(depth_out)

            pose_scale = getattr(depth_out, "metadata", {}).get("pose_scale")
            metadata = {
                **self._da3_checks(depth_out),
                "depth_backend": self.depth_backend,
                "pose_confidence": pose_conf,
                "low_confidence": pose_conf < self.min_pose_confidence,
                "image_size": [int(image.shape[1]), int(image.shape[0])],
            }
            if self.depth_backend == "scal3r" and pose_scale is not None:
                # Gauge scale SCAL3R's block alignment put on this frame's
                # block (see scal3r.sim3_or_se3_to_se3); kept for diagnostics.
                metadata["pose_scale"] = float(pose_scale)

            outputs.append(
                FramePerception(
                    frame=VideoFrame(
                        index=frame.index,
                        timestamp=frame.timestamp,
                        image_path=frame.image_path,
                        image=None,
                        metadata={**frame.metadata, **metadata},
                    ),
                    local_pose=local_pose,
                    intrinsics=intrinsics,
                    depth=depth,
                    objects=objects,
                    scene_tag=scene_tag,
                    image_to_depth=_resolve_image_to_depth(depth_out, depth, image.shape[:2], self.depth_backend),
                )
            )

        _report_frame_phase(chunk_id, len(outputs), time.time() - t_frames)
        return ChunkPerception(chunk_id=chunk_id, frames=outputs)


def build_unified_perception_backend(
    *,
    depth_backend: str,
    tracker: OpenVocabularyTrackingAdapter,
    device: str = "cuda",
    da3_model_id: str = "depth-anything/DA3NESTED-GIANT-LARGE-1.1",
    da3_process_res: int = 504,
    scal3r_config: str | None = None,
    scal3r_checkpoint: str | None = None,
    scal3r_work_dir: str | None = None,
    precomputed_scal3r_root: str | None = None,
    enable_scene_tag: bool = True,
    scene_classifier: SceneClassifier | None = None,
) -> UnifiedPerceptionBackend:
    depth_backend = depth_backend.lower()

    if depth_backend == "da3":
        from directme.perception.adapters.depth_anything3 import DepthAnything3Adapter

        depth = DepthAnything3Adapter(
            model_id=da3_model_id,
            device=device,
            process_res=da3_process_res,
        )

    elif depth_backend == "scal3r":
        from pathlib import Path
        from directme.perception.adapters.scal3r import (
            Scal3RDepthPoseAdapter,
            Scal3RRunner,
        )

        if not scal3r_config or not scal3r_checkpoint or not scal3r_work_dir:
            raise ValueError(
                "SCAL3R requires scal3r_config, scal3r_checkpoint, and scal3r_work_dir"
            )

        depth = Scal3RDepthPoseAdapter(
            runner=Scal3RRunner(
                config=scal3r_config,
                checkpoint=scal3r_checkpoint,
                device=device,
                save_dpt=1,
                save_xyz=0,
            ),
            precomputed_root=precomputed_scal3r_root or None,
            work_dir=Path(scal3r_work_dir),
            keep_work_dir=True,
        )


    else:
        raise ValueError(f"Unknown depth_backend={depth_backend}; use da3 or scal3r")

    return UnifiedPerceptionBackend(
        depth_backend=depth_backend,
        depth=depth,
        tracker=tracker,
        enable_scene_tag=enable_scene_tag,
        scene_classifier=scene_classifier or RuleBasedSceneClassifier(),
    )
