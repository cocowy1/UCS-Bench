import json
from types import SimpleNamespace

import numpy as np
from PIL import Image

from directme.demo.online_web.__main__ import Feed
from directme.mapping.analysis import snapshot
from directme.geometry.poses import SE3
from directme.perception.base import ChunkPerception, FramePerception, ObjectObservation


def test_replay_visibility():
    poses = [dict(frame_index=i, translation=[i, 0, 0], timestamp=i) for i in range(2)]
    observations = [dict(frame_index=i, p_world=[i, 0, 1]) for i in range(2)]
    graph = dict(metadata=dict(ego_pose_timeline=poses),
                 nodes=[dict(node_id=str(i), semantic_label="cup", observations=observations[i:])
                        for i in range(2)], edges=[dict(source="0", target="1")])
    first = snapshot(graph, poses[0], replay=True)
    assert first["nodes"] == {"0": ["cup", 0, 0, 1]}
    assert len(first["path"]) == 1 and not first["edges"]
    assert snapshot(graph, poses[1], replay=True)["edges"] == [["0", "1"]]


def test_incremental_images(tmp_path, monkeypatch):
    from examples import run_real_pipeline

    class Backend:
        def process_chunk(self, frames, chunk_id):
            return ChunkPerception(chunk_id, [
                FramePerception(f, SE3.from_translation([0, 0, 0]), intrinsics=np.eye(3), depth=np.ones((16, 16)),
                                objects=[ObjectObservation("cup", p_cam=(1, 1, 2))])
                for f in frames])

    monkeypatch.setattr(run_real_pipeline, "build_real_backend", lambda args: Backend())
    for i in range(3):
        Image.new("RGB", (16, 16)).save(tmp_path / f"{i}.jpg")
    feed = Feed("Live")
    feed.run(SimpleNamespace(config=None, toy=False, frames=tmp_path, fps=1, chunk_size=2, watch=False))
    assert feed.status == "Finished"
    commits = list(map(json.loads, feed.frames))
    assert [c["index"] for c in commits] == [1, 2]
    assert len(commits[0]["path"]) == 2
    assert all(img.startswith("data:image/jpeg") for img in commits[-1]["images"])
    assert commits[-1]["nodes"]

def test_watch_append(tmp_path, monkeypatch):
    import asyncio
    from directme.demo.online_web.__main__ import map_stream
    from examples import run_real_pipeline

    class Backend:
        def process_chunk(self, frames, chunk_id):
            return ChunkPerception(chunk_id, [
                FramePerception(f, SE3.identity()) for f in frames])

    monkeypatch.setattr(run_real_pipeline, "build_real_backend", lambda args: Backend())
    args = SimpleNamespace(config=None, toy=False, frames=tmp_path, fps=1, chunk_size=1, watch=True)
    feed = Feed("Live")

    async def check():
        task = asyncio.create_task(map_stream(args, feed, tmp_path / "run"))
        try:
            for i in range(2):
                Image.new("RGB", (16, 16)).save(tmp_path / f"{i}.jpg")
                while len(feed.frames) <= i:
                    if task.done():
                        await task
                    await asyncio.sleep(.05)
                assert json.loads(feed.frames[-1])["index"] == i
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(asyncio.wait_for(check(), timeout=8))


def test_question_uses_only_selected_commit(tmp_path):
    from directme.demo.online_web.questions import Questions, freeze
    from directme.mapping.scene_graph import SceneGraph

    graph = SceneGraph().to_dict()
    poses = [dict(frame_index=i, timestamp=float(i), T_world_from_camera=SE3.identity().to_list(),
                  translation=[0, 0, 0], chunk_id=0) for i in range(3)]
    graph["metadata"]["ego_pose_timeline"] = poses[:2]
    paths = {}
    for i in range(3):
        paths[i] = str(tmp_path / f"{i}.png")
        Image.new("RGB", (8, 8), (i, 0, 0)).save(paths[i])
    packed = freeze(graph, paths)
    graph["metadata"]["ego_pose_timeline"].append(poses[2])

    class Model:
        def answer_multimodal(self, system, text, images):
            assert [im.getpixel((0, 0))[0] for im in images] == [0, 1]
            return "ok"

    qa = Questions("fake")
    qa.model = Model()
    result = qa.answer(packed, "What do I see?")
    assert result["index"] == 1 and result["frames"] == [0, 1]
    assert result["answer"] == "ok"

    class RetryEnglish:
        def answer_multimodal(self, system, text, images):
            assert "Always respond in English" in system and "Answer in English only" in text
            return "A chair." if "Translate any" in text else "\u6905\u5b50"

    qa.model = RetryEnglish()
    result = qa.answer(packed, "\u8fd9\u662f\u4ec0\u4e48?")
    assert result["answer"] == "A chair."
    assert "Translate any" in result["prompt"]

    class ShortAnswer:
        def answer_multimodal(self, system, text, images):
            assert len(images) == 2
            if "previous selection" in text:
                return "The cup is visible in frame 1."
            return "A"

    qa.model = ShortAnswer()
    result = qa.answer(packed, "Where is the cup?", {"A": "Here", "B": "There"})
    assert result["choice"] == "A" and result["answer"] == "A"
    assert "frame 1" in result["explanation"]
    assert "previous selection" in result["followup"]
    assert "sentences in English" in result["prompt"]
    assert "In English" in result["followup"]


def test_online_dataset_uses_source_time_and_never_future_commits(tmp_path):
    import json
    from directme.demo.online_web.dataset import Dataset
    from directme.demo.online_web.questions import freeze

    path = tmp_path / "qa.json"
    path.write_text(json.dumps([dict(video_uid="clip", qid="test",
                                    question_timestamps="00:04:17",
                                    question="Where?", options={"A": "Here", "B": "There"},
                                    answer_label="B", evidence=["private"])]))
    dataset = Dataset(path, 4)
    graph = {"metadata": {"ego_pose_timeline": [{"frame_index": 0}, {"frame_index": 1}]}}
    packed = freeze(graph, {0: "/clip/frame_000255.png", 1: "/clip/frame_000256.png"})
    assert dataset.interval(packed) == (255, 256)
    items = dataset.available([(255, 256), (255, 260)], 12)
    assert len(items) == 1 and items[0]["commit"] == 12
    assert dataset.available([(255, 260)], 13) == []
    assert dataset.available([(240, 244)], 0) == []
    assert "answer_label" not in items[0] and "evidence" not in items[0]
    assert "B. There" in dataset.question("test")
    dataset.rows["test"]["answer_label"] = "A"
    assert dataset.available([(255, 256)], 12) == items


def test_display_floor_tilt_offset_and_outliers():
    from directme.demo.online_web.floor import estimate_floor

    rng = np.random.default_rng(4)
    x, z = rng.uniform(-2, 2, (2, 900))
    ground = np.column_stack((x, 1.5 + .4*x - .35*z, z))
    points = np.vstack((ground, rng.uniform(-1, 1, (500, 3))))
    result = estimate_floor(points, [[0, 0, 0]])
    basis = np.asarray(result["basis"])
    assert np.allclose(basis @ basis.T, np.eye(3))
    assert np.isclose(np.linalg.det(basis), 1)
    assert np.max(abs(ground @ basis[1] - result["offset"])) < .01
    assert estimate_floor([[1, 2, 3]]*200, [[0, 0, 0]]) is None
    assert estimate_floor(np.column_stack((x, z, np.ones_like(z))), [[0, 0, 0]]) is None


def test_library_isolates_clips_and_excludes_future_frames(tmp_path):
    import json
    from directme.demo.online_web.library import Library

    qa = tmp_path / "MC_QAs_v20"
    qa.mkdir()
    for vid in ("one", "two"):
        frames = tmp_path / "data_frames_1fps" / vid
        frames.mkdir(parents=True)
        for i in range(30):
            (frames / f"frame_{i:06}.png").touch()
        (qa / f"{vid}.json").write_text(json.dumps([dict(
            video_uid=vid, qid=vid, question="Where?", options={"A": "Here"},
            answer_label="A", question_timestamps="00:00:26")]))

    class Clip:
        def __init__(self, mode):
            self.start = 0

        def run(self, args):
            paths = sorted(Path(args.frames).glob("*.png"))
            assert len(paths) == 24
            assert all(p.resolve().parent.name == self.dataset.video for p in paths)
            self.intervals = [(int(paths[0].stem[6:]), int(paths[-1].stem[6:]))]

    from pathlib import Path
    lib = Library(SimpleNamespace(library=tmp_path, chunk_size=4), None, Clip)
    assert b"answer_label" not in lib.catalog
    for key in ("one", "two"):
        lib.load(key)
        assert lib.get(key).intervals == [(3, 26)]
    assert lib.get("one") is not lib.get("two")


def test_live_registration_retry_and_split(tmp_path):
    from directme.mapping.live_registration import LiveRegistration
    from directme.config import DirectMeConfig
    from directme.perception.base import VideoFrame

    class Backend:
        sees_overlap_frames = True

        def __init__(self):
            self.tracked = []

        def process_chunk(self, frames, chunk_id, overlap_frames):
            self.tracked.extend(f.index for f in frames)
            result = []
            for f in overlap_frames + frames:
                x = f.index * .1
                if (f.index == 5 and chunk_id == 5 and frames) or f.index == 6:
                    x += 5
                result.append(FramePerception(f, SE3.from_translation([x, 0, 0]),
                                              intrinsics=np.eye(3), depth=np.ones((16, 16))))
            return ChunkPerception(chunk_id, result)

    backend = Backend()
    mapper = LiveRegistration(backend, DirectMeConfig(run_dir=str(tmp_path)))
    for i in range(6):
        mapper.process_chunk([VideoFrame(i, i)], i)
    assert mapper.diagnostics["recovered"] and mapper.segment == 0
    assert np.allclose(mapper.engine.committed_frames[-1][1].translation, [.5, 0, 0])
    mapper.process_chunk([VideoFrame(6, 6)], 6)
    assert mapper.diagnostics["split"] and mapper.segment == 1
    assert len(mapper.engine.graph.metadata["ego_pose_timeline"]) == 1
    assert backend.tracked == list(range(7))


def test_online_explanations_are_distinct_from_choices():
    from directme.demo.online_web.questions import split_choice
    options = {"A": "Here", "B": "There"}
    assert split_choice("Choice: B\nEvidence: visible in frame 3", options) == ("B", "visible in frame 3")
    assert split_choice("A", options) == ("A", "")
    assert split_choice("Unclear", options) == (None, "Unclear")


def test_camera_forward_uses_optical_axis_even_while_stationary():
    pose = dict(frame_index=0, timestamp=0, translation=[4, 1, 2],
                T_world_from_camera=[[0, 0, -1, 4], [0, 1, 0, 1], [1, 0, 0, 2], [0, 0, 0, 1]])
    graph = dict(nodes=[], edges=[], metadata={"ego_pose_timeline": [pose]})
    assert snapshot(graph, pose)["forward"] == [-1, 0, 0]


def test_full_pixel_cloud_matches_reference_projection():
    import base64
    from directme.mapping.analysis import rgb_points

    depth = np.array([[1, 1, 4, 4], [0, np.nan, 3, 5], [1, 2, 3, 4]], dtype=np.float32)
    fp = SimpleNamespace(depth=depth, intrinsics=np.diag([2, 3, 1]), image_to_depth=np.eye(3))
    image = Image.fromarray(np.arange(36, dtype=np.uint8).reshape(3, 4, 3))
    pose = SE3.from_translation([1, -2, 3])
    _, cloud = rgb_points(fp, pose, image, stride=1, scale=.75, packed=True)
    raw = np.frombuffer(base64.b64decode(cloud["data"]), dtype=np.uint8).reshape(7, 3, 4)
    z = raw[:4].transpose(1, 2, 0).copy().view("<f4").reshape(3, 4)
    y, x = np.nonzero(z)
    assert cloud["count"] == len(x) == 10
    xyz = (np.c_[x, y, np.ones(len(x))] @ np.array(cloud["rays"]).T) * z[y, x, None] + cloud["origin"]
    assert np.allclose(np.c_[xyz, raw[4:, y, x].T], rgb_points(fp, pose, image, stride=1, scale=.75), atol=1e-5)


def test_english_viewer_copy():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "directme" / "demo"
    for folder in ("online_web", "web"):
        for path in (root / folder).iterdir():
            if path.suffix in {".js", ".html", ".css"}:
                assert not re.search(r"[\u3400-\u9fff]", path.read_text(encoding="utf-8")), path
    for name in ("online_web/index.html", "web/index.html", "web/workbench.html", "export_graph_3d.py"):
        assert '<html lang="en">' in (root / name).read_text(encoding="utf-8")
