"""Numerical regression for repeated rigid corrections at chunk boundaries."""
import numpy as np

from directme.geometry.chunk_alignment import SharedFrame
from directme.geometry.poses import SE3
from directme.mapping.pose_propagation import ChunkPosePropagator, is_valid_se3


def test_repeated_seam_corrections_preserve_rigid_motion():
    engine = ChunkPosePropagator()
    c, s = np.cos(0.25), np.sin(0.25)
    # A valid camera rotation rounded as in the float32 depth adapter.
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    anchor = SE3.from_rotation_translation(rotation, [0, 0, 0])
    assert is_valid_se3(anchor)
    step = SE3.from_translation([0.1, 0, 0])
    for i in range(60):
        result = engine.propagate(
            i, [SE3.identity(), step, step @ step],
            shared=[SharedFrame(anchor, SE3.identity())],
            refine_first=lambda first: anchor @ step,
        )
        assert result.accepted, (i, result.rejection_reason)
        assert all(is_valid_se3(p) for p in result.world_poses), i
        anchor = result.world_poses[-1]
    np.testing.assert_allclose(anchor.translation, [12*c, 12*s, 0], atol=1e-6)
