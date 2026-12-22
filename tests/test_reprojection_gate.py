import numpy as np
from directme.geometry.poses import SE3
from directme.geometry.reprojection import refine
from directme.geometry.chunk_alignment import SharedFrame
from directme.mapping.pose_propagation import ChunkPosePropagator


def sample():
    rng = np.random.default_rng(42)
    xyz = rng.uniform([-1, -.7, 2], [1, .7, 4], (120, 3))
    k = np.array([[350., 0, 256], [0, 350, 192], [0, 0, 1]])
    pixels = (xyz - [.2, 0, 0]) @ k.T
    return xyz, pixels[:, :2] / pixels[:, 2:], k


def test_small_translation_bad_rotation_corrected_before_anchor_and_jump():
    xyz, uv, k = sample()
    wrong = SE3.from_rotation_translation(np.diag([-1., 1., -1.]), [.24, 0, 0])
    report = {}
    def check(first):
        return refine(xyz, uv, k, first, 'gated', report)
    eye = SE3.identity()
    shift = SE3.from_translation([.1, 0, 0])
    prop = ChunkPosePropagator()
    out = prop.propagate(1, [eye, wrong, wrong @ shift],
                         shared=[SharedFrame(eye, eye, None, None)], refine_first=check)
    assert out.accepted and report['status'] == 'corrected'
    np.testing.assert_allclose(out.world_poses[0].translation, [.2, 0, 0], atol=1e-4)
    np.testing.assert_allclose(prop.current_world_end.translation, [.3, 0, 0], atol=1e-4)
    np.testing.assert_allclose(prop.current_world_end.rotation, np.eye(3), atol=1e-4)


def test_no_evidence_or_good_alignment():
    xyz, uv, k = sample()
    pose = SE3.from_translation([.2, 0, 0])
    report = {}
    assert refine(xyz, uv, k, pose, 'gated', report) is None
    assert report['status'] == 'passed'
    assert refine(xyz[:8], uv[:8], k, pose, 'gated', report) is None
    assert report['status'] == 'insufficient'
    assert refine(xyz, uv, k, pose, 'always', report) is None
    assert report['status'] == 'unverified'


def test_real_matching_single_new_frame_preserves_world_and_observation(tmp_path):
    from directme.config import DirectMeConfig
    from directme.mapping.offline_engine import OfflineMappingEngine
    from directme.perception.base import ChunkPerception, FramePerception, ObjectObservation, VideoFrame

    # Same textured scene observed twice, second estimate faces backwards.
    rgb = np.random.default_rng(11).integers(0, 256, (384, 512, 3), np.uint8)
    k = np.array([[175., 0, 128], [0, 175, 96], [0, 0, 1]])
    h = np.diag([.5, .5, 1.])
    depth = np.full((192, 256), 3.)
    wrong = SE3.from_rotation_translation(np.diag([-1., 1., -1.]), [.24, 0, 0])

    class Backend:
        sees_overlap_frames = True

        def process_chunk(self, frames, chunk_id, overlap_frames=None):
            return ChunkPerception(chunk_id, [
                FramePerception(f, wrong if f.index else SE3.identity(), k, depth,
                                objects=[ObjectObservation('cup', p_cam=(0, 0, 3))],
                                image_to_depth=h)
                for f in (overlap_frames or []) + frames
            ])

    cfg = DirectMeConfig(run_dir=str(tmp_path))
    cfg.mapping.seam_pnp = "gated"
    engine = OfflineMappingEngine(backend=Backend(), config=cfg)
    engine.process_chunk([VideoFrame(0, 0, image=rgb)], 0)
    events = engine.process_chunk([VideoFrame(1, 1, image=rgb)], 1)
    assert engine.graph.metadata["mapping_quality"][-1]["reprojection"]["status"] == "corrected"
    assert len(events) == 1
    np.testing.assert_allclose(events[0].p_world, [0, 0, 3], atol=.01)
    np.testing.assert_allclose(engine.committed_frames[0][1].matrix, np.eye(4), atol=.01)
    assert len(engine.graph.metadata["ego_pose_timeline"]) == 2
