"""Serve a 1 Hz graph as of each request, without including later depth inputs."""
import gzip
import json
import math
from pathlib import Path

from directme.mapping.scene_graph import SceneGraph


def windows(frames, chunk_size, times):
    """Emit a batch at a regular limit or immediately before a question is answered."""
    if chunk_size < 1 or not frames:
        raise ValueError("A nonempty frame sequence and positive batch size are required")
    stops = {}
    for t in times:
        if not math.isfinite(t) or t < 0:
            raise ValueError("Invalid question timestamp")
        stops.setdefault(min(len(frames), math.floor(t)+1), set()).add(math.floor(t))
    start = 0
    for stop in sorted(set(stops) | {len(frames)}):
        while start < stop:
            end = min(start + chunk_size, stop)
            batch = frames[start:end]
            if any(f.index != i or f.timestamp != i for i,f in enumerate(batch, start)):
                raise ValueError("Expected contiguous 1 Hz input from frame zero")
            yield batch, sorted(stops.get(end, ()))
            start = end


def snapshot_path(graph_path, timestamp):
    return Path(graph_path).parent / "prefixes" / f"{math.floor(timestamp)}.json.gz"


def save_prefix(graph_path, graph, uid, cutoff, last_input):
    if last_input > cutoff:
        raise ValueError("Future frame in depth inference")
    path = snapshot_path(graph_path, cutoff)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wt", compresslevel=2) as out:
        json.dump(dict(uid=uid, cutoff=cutoff, last_input=last_input, graph=graph.to_dict()),
                  out, allow_nan=False, separators=(",",":"))
    tmp.replace(path)


def read_prefix(graph_path, uid, timestamp):
    with gzip.open(snapshot_path(graph_path, timestamp), "rt") as stream:
        item = json.load(stream)
    graph = item["graph"]
    if (item["uid"] != uid or item["cutoff"] != math.floor(timestamp)
            or item["last_input"] > timestamp
            or any(p["timestamp"] > timestamp for p in graph["metadata"].get("ego_pose_timeline", []))
            or any(o["timestamp"] > timestamp for n in graph["nodes"] for o in n["observations"])):
        raise ValueError("Snapshot source or cutoff mismatch")
    return SceneGraph.from_dict(graph)
