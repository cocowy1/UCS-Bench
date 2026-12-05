"""Tests for the image-pixel / depth-grid coordinate mapping in unprojection.

Depth backends run on a down-scaled frame, so their depth maps and intrinsics
are in depth-map pixels while detector boxes and masks are in image pixels.
These tests pin down the mapping that reconciles the two (regression test for
the release graphs, in which every object position was ~60-80 degrees off).
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from directme.geometry.poses import SE3
from directme.geometry.unprojection import (
    backproject_pixel,
    intrinsics_in_image_pixels,
    resize_image_to_depth,
    robust_bbox_depth,
    unproject_bbox_center,
    unproject_mask_centroid,
)
from directme.perception.adapters.scal3r import (
    _check_processed_principal_point,
    scal3r_image_to_depth,
)

IMAGE = (1920, 1080)  # (width, height) of the detector image
DEPTH = (504, 280)    # DA3's processed grid for a 16:9 frame
K_DEPTH = np.array([[246.0, 0.0, 252.0], [0.0, 246.0, 140.0], [0.0, 0.0, 1.0]])  # depth-map pixels
BOX = (1200.0, 300.0, 1500.0, 500.0)  # an off-centre box in image pixels


def _expected_point(z: float, mapping: np.ndarray) -> np.ndarray:
    return backproject_pixel(1350.0, 400.0, z, intrinsics_in_image_pixels(K_DEPTH, mapping))


def test_unproject_bbox_center_maps_low_res_depth_to_image_pixels():
    depth = np.full((DEPTH[1], DEPTH[0]), 2.0, dtype=np.float32)
    mapping = resize_image_to_depth(IMAGE, DEPTH)

    centred = unproject_bbox_center((810.0, 440.0, 1110.0, 640.0), depth, K_DEPTH, image_to_depth=mapping)
    np.testing.assert_allclose(centred, [0.0, 0.0, 2.0], atol=1e-6)

    p = unproject_bbox_center(BOX, depth, K_DEPTH, image_to_depth=mapping)
    np.testing.assert_allclose(p, _expected_point(2.0, mapping), atol=1e-9)
    assert p[0] > 0 and p[1] < 0  # right of and above the optical axis, like its box


def test_depth_is_sampled_where_the_box_is():
    depth = np.full((DEPTH[1], DEPTH[0]), 2.0, dtype=np.float32)
    mapping = resize_image_to_depth(IMAGE, DEPTH)
    a = mapping @ np.array([BOX[0], BOX[1], 1.0])
    b = mapping @ np.array([BOX[2], BOX[3], 1.0])
    depth[int(a[1]):int(np.ceil(b[1])), int(a[0]):int(np.ceil(b[0]))] = 7.0  # the box's footprint

    assert unproject_bbox_center(BOX, depth, K_DEPTH, image_to_depth=mapping)[2] == pytest.approx(7.0)


def test_box_outside_depth_grid_is_rejected_instead_of_clipped():
    depth = np.full((DEPTH[1], DEPTH[0]), 2.0, dtype=np.float32)
    with pytest.raises(ValueError, match="image_to_depth"):
        robust_bbox_depth(BOX, depth)

    # A box touching the image border is fine when the depth map is the image grid.
    full_res = np.full((IMAGE[1], IMAGE[0]), 2.0, dtype=np.float32)
    assert robust_bbox_depth((1700.0, 900.0, 1920.0, 1080.0), full_res) == pytest.approx(2.0)


def test_mask_path_uses_image_centroid_and_depth_footprint():
    depth = np.full((DEPTH[1], DEPTH[0]), 2.0, dtype=np.float32)
    mapping = resize_image_to_depth(IMAGE, DEPTH)
    mask = np.zeros((IMAGE[1], IMAGE[0]), dtype=bool)
    mask[300:500, 1200:1500] = True
    depth[78:130, 315:394] = 5.0  # the mask's footprint on the depth grid

    p = unproject_mask_centroid(mask, depth, K_DEPTH, image_to_depth=mapping)
    assert p[2] == pytest.approx(5.0)
    # mask centroid of rows 300:500, cols 1200:1500 is (1349.5, 399.5) in image pixels
    np.testing.assert_allclose(
        p, backproject_pixel(1349.5, 399.5, 5.0, intrinsics_in_image_pixels(K_DEPTH, mapping)), atol=1e-9
    )

    with pytest.raises(ValueError, match="image_to_depth"):
        unproject_mask_centroid(mask, depth, K_DEPTH)


@pytest.mark.parametrize(
    "image, depth_size, scale, offset, centre",
    [
        ((1920, 1080), (518, 280), (518 / 1920, 294 / 1080), (0, 7), (960, 540)),
        ((1440, 1080), (518, 378), (518 / 1440, 392 / 1080), (0, 7), (720, 540)),
        ((1296, 968), (518, 378), (518 / 1296, 392 / 968), (0, 7), (648, 484)),
    ],
)
def test_scal3r_image_to_depth_matches_cover_resize_and_centre_crop(image, depth_size, scale, offset, centre):
    mapping = scal3r_image_to_depth(image, depth_size)
    np.testing.assert_allclose([mapping[0, 0], mapping[1, 1], -mapping[0, 2], -mapping[1, 2]], [*scale, *offset])

    # SCAL3R's centred processed principal point maps back onto the image centre.
    k_processed = np.array([[455.0, 0.0, depth_size[0] / 2], [0.0, 455.0, depth_size[1] / 2], [0.0, 0.0, 1.0]])
    k_image = intrinsics_in_image_pixels(k_processed, mapping)
    np.testing.assert_allclose(k_image[:2, 2], centre, atol=1e-6)
    _check_processed_principal_point(k_processed, depth_size)

    with pytest.raises(ValueError, match="principal point"):
        _check_processed_principal_point(k_processed + np.array([[0.0, 0.0, 40.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), depth_size)


def test_resolve_image_to_depth_fallbacks():
    from directme.perception.adapters.composed import _resolve_image_to_depth

    depth = np.zeros((280, 504), dtype=np.float32)
    legacy_output = SimpleNamespace(depth=depth)  # a DA3Output built before the field existed
    mapping = _resolve_image_to_depth(legacy_output, depth, (1080, 1920), "da3")
    np.testing.assert_allclose(np.diag(mapping), [504 / 1920, 280 / 1080, 1.0])

    same_grid = np.zeros((1080, 1920), dtype=np.float32)
    assert _resolve_image_to_depth(SimpleNamespace(depth=same_grid), same_grid, (1080, 1920), "da3") is None

    with pytest.raises(ValueError, match="image_to_depth"):
        _resolve_image_to_depth(legacy_output, depth, (1080, 1920), "scal3r")


def test_engine_localizes_detections_with_low_res_depth(tmp_path):
    from directme.config import DirectMeConfig
    from directme.mapping.offline_engine import OfflineMappingEngine
    from directme.perception.base import ChunkPerception, FramePerception, ObjectObservation, VideoFrame

    mapping = resize_image_to_depth(IMAGE, DEPTH)

    class FakeBackend:
        def process_chunk(self, frames, chunk_id):
            return ChunkPerception(chunk_id=chunk_id, frames=[
                FramePerception(
                    frame=VideoFrame(index=f.index, timestamp=f.timestamp, metadata={"pose_confidence": 1.0, "image_size": [1920, 1080]}),
                    local_pose=SE3.identity(),
                    intrinsics=K_DEPTH,
                    depth=np.full((280, 504), 2.0, dtype=np.float32),
                    objects=[ObjectObservation(label="Cup", track_id="t1", score=0.9, bbox_xyxy=BOX)],
                    image_to_depth=mapping,
                )
                for f in frames
            ])

    engine = OfflineMappingEngine(backend=FakeBackend(), config=DirectMeConfig(run_dir=str(tmp_path)))
    engine.process_chunk([VideoFrame(index=0, timestamp=0.0)], chunk_id=0)

    node = next(iter(engine.graph.nodes.values()))
    np.testing.assert_allclose(node.p_world, _expected_point(2.0, mapping), atol=1e-6)
    geometry = engine.graph.metadata["geometry"]["0"]
    assert geometry["intrinsics_image_px"][0][2] == pytest.approx(960.0)
    assert geometry["image_size"] == [1920, 1080] and geometry["depth_size"] == [504, 280]


def test_gpu_lock_key_takes_an_explicit_key():
    from directme.perception.adapters.composed import _gpu_lock_key, _gpu_lock_key as key_fn

    key_fn.cache_clear()
    try:
        assert _gpu_lock_key()  # some non-empty key even without explicit configuration
        os.environ["DIRECTME_GPU_LOCK_KEY"] = "3"
        key_fn.cache_clear()
        assert _gpu_lock_key() == "3"
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # what ultralytics' select_device leaves behind
        key_fn.cache_clear()
        assert _gpu_lock_key() == "3"  # the explicit key still wins
    finally:
        os.environ.pop("DIRECTME_GPU_LOCK_KEY", None)
        key_fn.cache_clear()


def test_gpu_depth_lock_serialises_processes_sharing_a_key():
    import multiprocessing as mp
    import time

    from directme.perception.adapters.composed import _gpu_depth_lock, _gpu_lock_key

    def holder(hold_s, queue):
        os.environ["DIRECTME_GPU_LOCK_KEY"] = f"pytest-{os.getppid()}"
        _gpu_lock_key.cache_clear()
        with _gpu_depth_lock():
            queue.put(time.time())
            time.sleep(hold_s)

    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    first = ctx.Process(target=holder, args=(2.0, queue))
    first.start()
    assert queue.get(timeout=20)  # first holds the lock
    time.sleep(0.3)
    second = ctx.Process(target=holder, args=(0.0, queue))
    t0 = time.time()
    second.start()
    queue.get(timeout=20)  # second may only enter once the first has let go
    waited = time.time() - t0
    first.join(timeout=20)
    second.join(timeout=20)
    assert waited > 0.8


def test_per_frame_work_pauses_while_a_depth_forward_runs():
    import time

    from directme.perception.adapters.composed import (
        _gpu_depth_lock,
        _gpu_lock_key,
        _gpu_sync_paths,
        _wait_while_depth_forward_runs,
    )

    os.environ["DIRECTME_GPU_LOCK_KEY"] = f"pytest-pause-{os.getppid()}"
    _gpu_lock_key.cache_clear()
    try:
        lock_path, busy_path = _gpu_sync_paths()
        t0 = time.time()
        with _gpu_depth_lock():
            assert busy_path.exists()
            # a "reader" in the same process: the lock is held, so it must wait
            import threading

            def reader():
                _wait_while_depth_forward_runs()

            thread = threading.Thread(target=reader)
            thread.start()
            time.sleep(1.5)
            assert thread.is_alive()  # still paused while the forward runs
        thread.join(timeout=10)
        assert not thread.is_alive()
        waited = time.time() - t0 - 1.5
        assert waited >= 0.0 and not busy_path.exists()
    finally:
        os.environ.pop("DIRECTME_GPU_LOCK_KEY", None)
        _gpu_lock_key.cache_clear()


def test_stale_busy_flag_is_removed_instead_of_stalling_lanes():
    from directme.perception.adapters.composed import _gpu_depth_lock, _gpu_lock_key, _gpu_sync_paths, _wait_while_depth_forward_runs

    os.environ["DIRECTME_GPU_LOCK_KEY"] = f"pytest-stale-{os.getppid()}"
    _gpu_lock_key.cache_clear()
    try:
        lock_path, busy_path = _gpu_sync_paths()
        busy_path.touch()  # left behind by a crashed forward: no lock is held
        t0 = time.time()
        _wait_while_depth_forward_runs()
        assert time.time() - t0 < 1.0
        assert not busy_path.exists()
    finally:
        os.environ.pop("DIRECTME_GPU_LOCK_KEY", None)
        _gpu_lock_key.cache_clear()

