"""On-demand, isolated UCS-Bench clips with bounded server-side caching."""
import copy
import json
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

from .dataset import Dataset


class Library:
    def __init__(self, args, questions, feed_type):
        self.args = args
        self.questions = questions
        self.feed_type = feed_type
        self.datasets = {}
        self.cache = OrderedDict()
        self.lock = threading.Lock()
        self.worker = threading.Lock()
        catalog = {}
        qa_dir = args.library / "MC_QAs_v20"
        if not qa_dir.is_dir():
            qa_dir = args.library / "data_v20"
        for path in sorted(qa_dir.glob("*.json")):
            entries = json.loads(path.read_text(encoding="utf-8"))
            if not entries:
                continue
            dataset = Dataset(path, args.chunk_size, entries)
            video = dataset.video
            if not video or Path(video).name != video or video in (".", ".."):
                raise ValueError("Invalid video ID")
            for qid, row in dataset.rows.items():
                self.datasets[qid] = dataset
                catalog.setdefault(video, []).append(dict(
                    qid=qid, time=row["time"], timestamp=row["question_timestamps"],
                    question=row["question"], options=row["options"], category=row.get("category", "")))
        for rows in catalog.values():
            rows.sort(key=lambda row: row["time"])
        self.catalog = json.dumps(catalog, ensure_ascii=False).encode()

    def get(self, qid):
        with self.lock:
            return self.cache.get(qid)

    def load(self, qid):
        dataset = self.datasets[qid]
        if self.get(qid):
            return
        if not self.worker.acquire(blocking=False):
            raise BlockingIOError
        try:
            end = int(dataset.rows[qid]["time"])
            root = self.args.library / "data_frames_1fps" / dataset.video
            paths = sorted(root.glob("frame_*.png"))
            paths = [p for p in paths if p.stem[6:].isdigit() and int(p.stem[6:]) <= end][-24:]
            if not paths or end-int(paths[-1].stem[6:]) >= self.args.chunk_size:
                raise FileNotFoundError("No matching source frames")
            feed = self.feed_type("Live")
            feed.questions = self.questions
            feed.dataset = dataset
            args = copy.copy(self.args)
            feed.clip_dir = tempfile.TemporaryDirectory(prefix="directme-clip-")
            folder = feed.clip_dir.name
            for path in paths:
                (Path(folder) / path.name).symlink_to(path.resolve())
            args.frames = folder
            feed.run(args)
            if not any(t["qid"] == qid for t in dataset.available(feed.intervals, feed.start)):
                raise RuntimeError("No accepted snapshot at the question time")
            with self.lock:
                self.cache[qid] = feed
                if len(self.cache) > 8:
                    self.cache.popitem(last=False)
        finally:
            self.worker.release()
