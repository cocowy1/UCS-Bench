"""Build one self-contained replay from the same RGB, depth, calibration and poses."""
import gzip
import json
import os
import tempfile
from PIL import Image
from pathlib import Path




from directme.config import DirectMeConfig
from directme.mapping.offline_engine import OfflineMappingEngine
from directme.perception.adapters.scal3r import Scal3RDepthPoseAdapter

from directme.perception.base import ChunkPerception, FramePerception, ObjectObservation, VideoFrame
from directme.mapping.analysis import analysis_frame

SAMPLE = Path("tmp/online_replay_geom_v1")

SOURCE = Path("tmp/directme_scal3r_full_pipeline")


class ReplayBackend:
    def __init__(self, source, geometry):
        self.source = source
        self.geometry = geometry

    def process_chunk(self, frames, chunk_id):
        boxes = [[] for _ in frames]
        for node in self.source["nodes"]:
            for obs in node["observations"]:
                i = obs["frame_index"]
                if Path(obs["keyframe_path"]).resolve() != Path(frames[i].image_path).resolve():
                    raise ValueError("Observation and RGB source disagree")
                boxes[i].append(ObjectObservation(
                    node["semantic_label"], track_id=obs["track_id"],
                    score=obs["confidence"], bbox_xyxy=tuple(obs["bbox_xyxy"])))
        return ChunkPerception(chunk_id, [
            FramePerception(frame=f, local_pose=g.pose_local, intrinsics=g.intrinsics,
                            depth=g.depth, image_to_depth=g.image_to_depth, objects=b)
            for f, g, b in zip(frames, self.geometry, boxes, strict=True)])


def build():
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    src = json.loads((SOURCE / "directme_mapping_run/scene_graph.json").read_text())
    frames = [VideoFrame(i, p["timestamp"], str(SOURCE / "extracted_frames" / f"{i:06d}.jpg"))
              for i, p in enumerate(src["metadata"]["ego_pose_timeline"])]
    for f in frames:
        with Image.open(f.image_path) as im:
            f.metadata["image_size"] = list(im.size)
    adapter = Scal3RDepthPoseAdapter(precomputed_root=SAMPLE / "geometry")
    geometry = adapter.infer_frames(frames, 0)
    config = DirectMeConfig()
    config.run_dir = str(SAMPLE / "mapping")
    engine = OfflineMappingEngine(ReplayBackend(src, geometry), config=config)
    engine.process_chunk(frames, 0)
    if len(engine.committed_frames) != len(frames):
        raise ValueError("Incomplete mapping")
    graph = engine.graph.to_dict()
    timeline = graph["metadata"]["ego_pose_timeline"]
    with tempfile.NamedTemporaryFile(dir=SAMPLE, delete=False) as tmp:
        with gzip.open(tmp, "wt") as stream:
            for record, (fp, pose) in zip(timeline, engine.committed_frames, strict=True):
                data = analysis_frame(graph, record, fp, pose, scale=engine.committed_scale, replay=True)
                stream.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    Path(tmp.name).replace(SAMPLE / "aligned.jsonl.gz")
    print(len(timeline), "frames,", len(graph["nodes"]), "nodes")


if __name__ == "__main__":
    build()
