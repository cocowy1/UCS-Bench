"""Bind UCS-Bench questions to committed prefixes of a 1 fps video."""
import json
import re
import zlib
from pathlib import Path


class Dataset:
    def __init__(self, path, chunk_size, rows=None):
        rows = rows or json.loads(path.read_text(encoding="utf-8"))
        self.video = rows[0]["video_uid"].strip().removesuffix("-mcq")
        self.rows = {}
        self.chunk_size = chunk_size
        for row in rows:
            if row["video_uid"].strip().removesuffix("-mcq") != self.video:
                raise ValueError("Expected one video per QA file")
            h, m, s = map(float, row["question_timestamps"].split(":"))
            row["time"] = h * 3600 + m * 60 + s
            self.rows[row["qid"]] = row

    def interval(self, packed):
        _, paths = json.loads(zlib.decompress(packed))
        times = []
        for name in paths.values():
            path = Path(name)
            match = re.fullmatch(r"frame_(\d+)", path.stem)
            if not match or path.parent.name != self.video:
                raise ValueError("QA requires matching <video_uid>/frame_NNNNNN 1 fps sources")
            times.append(int(match[1]))
        return min(times), max(times)

    def available(self, intervals, start):
        items = []
        for row in sorted(self.rows.values(), key=lambda r: r["time"]):
            for i in reversed(range(len(intervals))):
                first, last = intervals[i]
                if 0 <= row["time"] - last < self.chunk_size:
                    items.append(dict(qid=row["qid"], question=row["question"],
                                      options=row["options"], category=row.get("category", ""),
                                      timestamp=row["question_timestamps"], video=self.video,
                                      commit=start+i, first=first, last=last))
                    break
        return items

    def question(self, qid):
        row = self.rows[qid]
        options = "\n".join(f"{k}. {v}" for k, v in row["options"].items())
        return f"{row['question']}\n{options}\nSelect the best option."
