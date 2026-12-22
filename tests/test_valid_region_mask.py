import base64

import numpy as np
import pytest
from PIL import Image

from directme.config import DirectMeConfig
from directme.geometry.poses import SE3
from directme.geometry.valid_region_mask import depth_mask, mask_perception, prepare_frame, valid_region_mask
from directme.mapping.analysis import rgb_points
from directme.mapping.offline_engine import OfflineMappingEngine
from directme.perception.base import ChunkPerception, FramePerception, ObjectObservation, VideoFrame


def padded():
    rgb = np.full((100, 160, 3), 140, np.uint8)
    rgb[:2] = 4
    rgb[:, -4:] = 8
    rgb[40:80, 45:90] = 0
    return rgb


def test_padding_preserves_furniture_and_source():
    rgb = padded()
    original = rgb.copy()
    valid = valid_region_mask(rgb)
    assert not valid[:3].any() and not valid[:, -5:].any()
    assert valid[3:, :155].all()
    assert np.array_equal(rgb, original)
    for image in (np.zeros_like(rgb), np.full_like(rgb, 180)):
        assert valid_region_mask(image).all()
    rgb[:30] = 0
    assert valid_region_mask(rgb)[:, 60].all()


def test_projection_matches_rgb_sampling_with_crop_and_resize():
    transform = np.array([[.5, 0, -6], [0, .5, 0], [0, 0, 1]])
    valid = depth_mask((50, 72), transform, [0, 3, 155, 100], (100, 160))
    assert not valid[:2].any() and valid[2:].all()
    with pytest.raises(ValueError, match="Missing RGB"):
        depth_mask((50, 72), None, [0, 3, 155, 100], (100, 160))


def test_packed_comparison_layer_is_not_used_for_floor_or_mapping():
    rgb = padded()
    source = VideoFrame(0, 0, image=rgb)
    k = np.diag([10., 10., 1.])
    depth = np.ones((100, 160))
    fp = FramePerception(prepare_frame(source), SE3.identity(), k, depth)
    result = mask_perception(fp)
    assert source.metadata == {} and np.all(depth == 1)
    assert result.intrinsics is k and result.frame.image is rgb
    assert mask_perception(result) is result
    preview, cloud = rgb_points(result, SE3.identity(), Image.fromarray(rgb), stride=1, packed=True)
    bits = np.unpackbits(np.frombuffer(base64.b64decode(cloud["excluded"]), np.uint8), bitorder="little")
    assert np.array_equal(bits.reshape(depth.shape), ~valid_region_mask(rgb))
    assert all(p[0] < 15.5 and p[1] >= .3 for p in preview)
    assert cloud["count"] == depth.size
    assert len(rgb_points(result, SE3.identity(), Image.fromarray(rgb), stride=1)) == 97*155


@pytest.mark.parametrize("enabled,with_border", [(True, True), (False, True), (True, False)])
def test_engine_overlap_and_object_depth(tmp_path, enabled, with_border):
    rgb = padded() if with_border else np.full_like(padded(), 160)
    path = tmp_path / "source.png"
    Image.fromarray(rgb).save(path)
    depth = np.ones((100, 160))
    masked = enabled and with_border

    class Backend:
        sees_overlap_frames = True

        def process_chunk(self, frames, chunk_id, overlap_frames=None):
            batch = (overlap_frames or []) + frames
            assert all(("valid_region_xyxy" in f.metadata) == masked for f in batch)
            return ChunkPerception(chunk_id, [
                FramePerception(f, SE3.identity(), np.eye(3), depth, objects=[
                    ObjectObservation("border", bbox_xyxy=(156, 10, 160, 50)),
                    ObjectObservation("chair", bbox_xyxy=(50, 50, 75, 65))])
                for f in batch])

    cfg = DirectMeConfig.from_dict({"mapping": {"valid_region_mask": enabled}})
    cfg.run_dir = str(tmp_path)
    engine = OfflineMappingEngine(Backend(), cfg)
    for i in range(2):
        events = engine.process_chunk([VideoFrame(i, i, str(path))], i)
        assert {e.label for e in events} == ({"chair"} if masked else {"border", "chair"})
        assert bool(engine._shared_tail[-1].depth[0, 0]) != masked
        if not masked:
            assert engine.committed_frames[-1][0].depth is depth
    row = engine.graph.metadata["mapping_quality"][-1]
    assert row["overlap"] == 1
    assert row.get("masked_depth_pixels", 0) == (100*160 - 97*155 if masked else 0)
    assert np.all(depth == 1)


@pytest.mark.parametrize("shape", ["circle", "ellipse", "irregular"])
def test_nonrectangular_aperture_and_depth_sampling(shape):
    y, x = np.ogrid[-100:101, -100:101]
    if shape == "irregular":
        inside = (np.abs(x) + np.abs(y) < 112) & ((x < 40) | (y < 15))
    else:
        inside = (x/98)**2 + (y/(98 if shape == "circle" else 72))**2 <= 1
    image = np.zeros((201, 201, 3), np.uint8)
    image[inside] = 130
    image[90:115, 90:110] = 0
    image[4:12, 3:20] = 255
    mask = valid_region_mask(image)
    assert not mask[6, 10] and not mask[-3, -3]
    assert mask[100,100] and mask[100,160]
    if shape == "irregular":
        assert not mask[130,155]
    frame = prepare_frame(VideoFrame(0,0,image=image))
    assert "valid_region_bits" in frame.metadata
    fp = FramePerception(frame, SE3.identity(), np.eye(3), np.ones((101,101)),
                         image_to_depth=np.diag([.5,.5,1.]))
    assert np.array_equal(mask_perception(fp).depth > 0, mask[::2,::2])


def test_corner_text_on_dark_background_does_not_remove_interior():
    image = np.full((400, 400, 3), 100, np.uint8)
    for y,x in [(5,10),(350,300),(200,160)]:
        image[y:y+32,x:x+80] = 30
        for i in range(6):
            image[y+6:y+24,x+5+i*10:x+8+i*10] = 245
    valid = valid_region_mask(image)
    assert not valid[15,15] and not valid[365,305]
    assert valid[210,165] and valid[100,100]
