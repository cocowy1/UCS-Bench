"""Read-only, per-video audit of saved 1 Hz DirectMe graphs."""
import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def inspect_graph(graph, times, nframes):
    meta = graph["metadata"]
    drift = meta.get("drift_telemetry", {})
    poses = meta.get("ego_pose_timeline", [])
    by_frame = {p["frame_index"]: p for p in poses}
    valid = set(by_frame)
    spans = {}
    for pose in poses:
        t = pose["timestamp"]
        lo, hi = spans.get(pose["chunk_id"], (t, t))
        spans[pose["chunk_id"]] = (min(lo,t),max(hi,t))
    chunks = [p["chunk_id"] for p in poses]
    observed = np.array(sorted({p["timestamp"] for p in poses}))
    boundaries = [(a, b) for a, b in zip(poses, poses[1:]) if a["chunk_id"] != b["chunk_id"]]
    consecutive = [(a, b) for a, b in boundaries if b["frame_index"] == a["frame_index"] + 1]
    def pinned(a, b):
        return np.max(np.abs(np.subtract(a["T_world_from_camera"], b["T_world_from_camera"]))) < 1e-5
    nodes = graph["nodes"]
    tracks = {}
    track_frames = {}
    obs = []
    for node in nodes:
        for o in node["observations"]:
            if o.get("track_id"):
                tracks.setdefault((node["semantic_label"], o["track_id"]), set()).add(node["node_id"])
                track_frames.setdefault((node["semantic_label"],o["track_id"]), []).append(
                    (o["frame_index"], node["node_id"]))
            obs.append(o)
    quick_splits = 0
    for seq in track_frames.values():
        if len(seq) > 1:
            seq.sort()
            quick_splits += any(0 < b-a <= 5 and i != j for (a,i),(b,j) in zip(seq,seq[1:]))
    rejected = drift.get("rejected_chunks", [])
    row = dict(frames=nframes, poses=len(poses), missing=nframes-len(valid),
               duplicate_frames=len(poses)-len(valid),
               unordered=sum(a["timestamp"] >= b["timestamp"] for a,b in zip(poses, poses[1:])),
               chunks=drift.get("n_chunks_seen", len(set(chunks))),
               rejected=drift.get("n_chunks_rejected",len(rejected)),
               rejected_jump=sum("translation_jump" in r for _,r in rejected),
               boundaries=len(boundaries), consecutive=len(consecutive),
               pinned=sum(pinned(a,b) for a,b in consecutive),
               gaps=len(boundaries)-len(consecutive),
               scales=len(drift.get("per_chunk_scale", [])),
               questions=len(times), straddling=sum(any(lo<=t<hi for lo,hi in spans.values()) for t in times), no_prior=sum(not len(observed) or t<observed[0] for t in times),
               after_end=sum(t>=nframes for t in times),
               missing_in_video=sum(0<=t<nframes and math.floor(t) not in valid for t in times),
               missing_at_q=sum(math.floor(t) not in valid for t in times),
               stale_10s=sum(not ((observed<=t)&(observed>=t-10)).any() for t in times),
               nodes=len(nodes), singletons=sum(len(n["observations"])==1 for n in nodes),
               quick_splits=quick_splits, tracks=len(tracks), split_tracks=sum(len(ids)>1 for ids in tracks.values()),
               observations=len(obs), checked=0, behind=0, offscreen=0, outside_box=0,
               invalid=0, world_error=0, bad_rotation=0, p95_box_offset=None)
    if poses:
        rot = np.array([p["T_world_from_camera"] for p in poses])[:,:3,:3]
        row["bad_rotation"] = int(((np.abs(np.linalg.det(rot)-1)>1e-3) |
             (np.max(np.abs(rot.transpose(0,2,1)@rot-np.eye(3)),axis=(1,2))>1e-3)
             | ~np.isfinite(rot).all((1,2))).sum())
    geos = meta.get("geometry", {})
    samples = []
    for o in obs:
        p = by_frame.get(o["frame_index"])
        if not p or not o.get("bbox_xyxy") or not o.get("p_cam"):
            continue
        geo = geos.get(str(p["chunk_id"]), {})
        k = p.get("intrinsics_image_px", geo.get("intrinsics_image_px"))
        size = p.get("image_size", geo.get("image_size"))
        if k and size:
            samples.append((o, p, k, size))
    if samples:
        row["checked"] = len(samples)
        o,p,k,size = zip(*samples)
        cam = np.array([a["p_cam"] for a in o])
        world = np.array([a["p_world"] for a in o])
        T = np.array([a["T_world_from_camera"] for a in p])
        xyz = (T[:,:3,:3] @ cam[:,:,None])[:,:,0] + T[:,:3,3]
        row["invalid"] = int((~np.isfinite(xyz+world).all(1)).sum())
        row["world_error"] = int((np.linalg.norm(xyz-world,axis=1)>1e-4).sum())
        row["behind"] = int((cam[:,2]<=0).sum())
        uv = (np.array(k) @ cam[:,:,None])[:,:2,0] / np.maximum(cam[:,2:],1e-9)
        box = np.array([a["bbox_xyxy"] for a in o])
        row["offscreen"] = int(((uv<0)|(uv>=size)).any(1).sum())
        row["outside_box"] = int(((uv<box[:,:2]-2)|(uv>box[:,2:]+2)).any(1).sum())
        err = np.linalg.norm(uv-(box[:,:2]+box[:,2:])/2,axis=1)
        row["p95_box_offset"] = round(float(np.percentile(err,95)),3)
    return row


def audit(task):
    uid, path, folder, times = task
    count = sum(p.suffix.lower() in {".jpg",".png",".jpeg",".webp"} for p in folder.iterdir())
    return dict(uid=uid, **inspect_graph(json.loads(path.read_bytes()), times, count))


def main():
    from directme.eval.eval_ucsbench import load_qa_items_from_dir

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graphs","frames","qa","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    qas = load_qa_items_from_dir(str(args.qa))
    ids = [q.qid for group in qas.values() for q in group]
    if len(ids)!=len(set(ids)):
        raise ValueError("Duplicate question IDs")
    tasks = [(uid, args.graphs/uid/"directme_mapping_run/scene_graph.json", args.frames/uid,
              [float(q.question_timestamp) for q in group]) for uid,group in sorted(qas.items())]
    args.out.mkdir(parents=True,exist_ok=True)
    schedule = {uid:sorted(set(times)) for uid,_,_,times in tasks}
    (args.out/"schedule.json").write_text(json.dumps(schedule,indent=2))
    with ProcessPoolExecutor(max_workers=4) as pool, (args.out/"videos.csv").open("w") as f:
        rows = []
        for row in pool.map(audit,tasks):
            if not rows:
                writer = csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            if len(rows)%25==0:
                f.flush()
                print(len(rows),flush=True)
    summary = {k:dict(total=int(sum(r[k] for r in rows)),videos=sum(bool(r[k]) for r in rows))
               for k in rows[0] if k not in ("uid","p95_box_offset")}
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__ == "__main__":
    main()
