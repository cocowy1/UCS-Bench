#!/usr/bin/env python3
"""Parallel, resumable scene-graph rebuild: one build process per GPU slot.

    python tools/rebuild_graphs_driver.py plan   --graph_root ROOT --uids_file ALL.txt --gpus 0,1,2,3 [--lanes_per_gpu 3]
    python tools/rebuild_graphs_driver.py launch --graph_root ROOT
    python tools/rebuild_graphs_driver.py status --graph_root ROOT
    python tools/rebuild_graphs_driver.py retry  --graph_root ROOT        # OOM-aborted videos, one lane per GPU

``plan`` balances the videos over ``gpus x lanes_per_gpu`` shards by frame
count (longest first) and writes ``<graph_root>/plan.json``. ``launch`` starts
one detached supervisor per shard; each runs ``tools/build_missing_graphs.py``
on its shard pinned to one GPU and restarts it after a crash, blacklisting a
video that makes no progress twice. Several lanes share a GPU: DA3's chunk
forward is serialised across them by a file lock (``composed._gpu_depth_lock``)
and an OOM aborts the video instead of halving the chunk, recording it for a
later single-lane ``retry``. A video counts as built only once the build
process has written its ``BUILD_OK`` marker (``scene_graph.json`` itself is
saved after every chunk), so ``launch`` resumes an interrupted run without
keeping half-built graphs. ``status`` summarises
progress from the plan and the logs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
BUILD = REPO / "tools" / "build_missing_graphs.py"
THREAD_ENV = {"OMP_NUM_THREADS": "6", "MKL_NUM_THREADS": "6"}


def _graph_json(root: Path, uid: str) -> Path:
    return root / uid / "directme_mapping_run" / "scene_graph.json"


DONE_MARKER = "BUILD_OK"  # written by the build script once every chunk of a video is done


def _graph_exists(root: Path, uid: str) -> bool:
    """True only for a *complete* graph: the JSON is saved after every chunk, so
    a file without the marker may be the debris of an interrupted run."""
    p = _graph_json(root, uid)
    return p.is_file() and p.stat().st_size > 0 and (p.parent / DONE_MARKER).is_file()


def _read_uids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]


def _video_frames(frames_root: Path, uid: str) -> int:
    d = frames_root / uid
    return len([x for x in os.listdir(d) if x.endswith(".png")]) if d.is_dir() else 0


def _oom_recorded(root: Path) -> set[str]:
    f = root / "oom_failed.txt"
    return set(_read_uids(f)) if f.exists() else set()


# ---------------------------------------------------------------------------
def cmd_plan(args: argparse.Namespace) -> None:
    root = Path(args.graph_root)
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    frames_root = Path(args.frames_root)
    uids = _read_uids(Path(args.uids_file))
    frames = {u: _video_frames(frames_root, u) for u in uids}
    no_frames = [u for u, n in frames.items() if n == 0]
    todo = sorted((u for u, n in frames.items() if n > 0), key=lambda u: -frames[u])

    n_shards = len(gpus) * args.lanes_per_gpu
    shards: list[list[str]] = [[] for _ in range(n_shards)]
    load = [0] * n_shards
    for u in todo:  # longest-processing-time-first
        i = load.index(min(load))
        shards[i].append(u)
        load[i] += frames[u]

    plan = {
        "graph_root": str(root),
        "frames_root": str(frames_root),
        "gpus": gpus,
        "lanes_per_gpu": args.lanes_per_gpu,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_videos": len(todo),
        "total_frames": int(sum(load)),
        "already_built": sum(1 for u in todo if _graph_exists(root, u)),
        "videos_without_frames": no_frames,
        "shards": [
            {"gpu": gpus[i // args.lanes_per_gpu], "slot": i % args.lanes_per_gpu, "uids": shards[i], "frames": load[i]}
            for i in range(n_shards)
        ],
    }
    (root / "shards").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    print(f"[plan] {plan['n_videos']} videos, {plan['total_frames']} frames over {n_shards} lanes "
          f"({len(gpus)} GPUs x {args.lanes_per_gpu}); already built: {plan['already_built']}; "
          f"no frames: {len(no_frames)}")
    for s in plan["shards"]:
        print(f"  gpu {s['gpu']} slot {s['slot']}: {len(s['uids'])} videos, {s['frames']} frames")


def _lane_name(shard: dict) -> str:
    return f"lane_g{shard['gpu']}s{shard['slot']}"


def _spawn_supervisor(root: Path, plan_file: Path, index: int, log_name: str) -> int:
    env = dict(os.environ, **THREAD_ENV)
    log = open(root / "logs" / log_name, "a", encoding="utf-8")
    proc = subprocess.Popen(
        [PY, str(Path(__file__).resolve()), "supervise", "--plan", str(plan_file), "--shard", str(index)],
        cwd=str(REPO), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return proc.pid


def cmd_launch(args: argparse.Namespace) -> None:
    root = Path(args.graph_root)
    plan_file = root / "plan.json"
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    pids = {}
    for i, shard in enumerate(plan["shards"]):
        name = _lane_name(shard)
        marker = root / f"{name}.done"
        if marker.exists() and not args.force:
            print(f"[launch] {name}: already done")
            continue
        marker.unlink(missing_ok=True)
        pids[name] = _spawn_supervisor(root, plan_file, i, f"{name}.log")
        print(f"[launch] {name}: supervisor pid {pids[name]} ({len(shard['uids'])} videos, gpu {shard['gpu']})")
    (root / "PIDS").write_text("\n".join(f"{k} {v}" for k, v in pids.items()) + "\n", encoding="utf-8")


def cmd_supervise(args: argparse.Namespace) -> None:
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    shard = plan["shards"][args.shard]
    root = Path(plan["graph_root"])
    uids = list(shard["uids"])
    name = _lane_name(shard)
    oom_file = root / "oom_failed.txt"
    uid_file = root / "shards" / f"{name}.txt"
    # DIRECTME_GPU_LOCK_KEY: ultralytics rewrites CUDA_VISIBLE_DEVICES inside the
    # build process, so the depth lock must not derive its key from it.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard["gpu"]), DIRECTME_GPU_LOCK_KEY=str(shard["gpu"]),
               PYTHONPATH=str(REPO), **THREAD_ENV)
    blacklisted: list[str] = []
    print(f"[{name}] start: {len(uids)} videos on GPU {shard['gpu']}", flush=True)
    while True:
        # Main lanes leave OOM-aborted videos to the retry pass; the retry lanes
        # are exactly the pass that must not skip them.
        oom = set() if plan.get("oom_retry") else _oom_recorded(root)
        todo = [u for u in uids if not _graph_exists(root, u) and u not in blacklisted and u not in oom]
        if not todo:
            break
        uid_file.write_text("\n".join(todo) + "\n", encoding="utf-8")
        print(f"[{name}] (re)starting build: {len(todo)} videos left", flush=True)
        subprocess.call(
            [PY, str(BUILD), "--graph_root", str(root), "--uids_file", str(uid_file),
             "--frames_root", str(plan["frames_root"]),
             "--perception_device", "cuda", "--oom_policy", "abort", "--oom_failed_file", str(oom_file),
             "--done_marker", DONE_MARKER],
            cwd=str(REPO), env=env,
        )
        stuck = [u for u in todo if not _graph_exists(root, u)]
        if stuck and all(u in stuck for u in todo):
            # Nothing was built this round: the first video is the one that keeps failing.
            blacklisted.append(stuck[0])
            print(f"[{name}] BLACKLISTED {stuck[0]} (no progress twice in a row; see the traceback above)", flush=True)
    remaining = [u for u in uids if not _graph_exists(root, u)]
    print(f"[{name}] FINISHED: {len(uids) - len(remaining)}/{len(uids)} graphs built; "
          f"not built: {remaining}; blacklisted: {blacklisted}", flush=True)
    (root / f"{name}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")


def cmd_retry(args: argparse.Namespace) -> None:
    """Videos that OOM'd while sharing a GPU, rebuilt alone: one lane per GPU."""
    root = Path(args.graph_root)
    todo = [u for u in sorted(_oom_recorded(root)) if not _graph_exists(root, u)]
    if not todo:
        print("[retry] nothing to retry")
        return
    frames = {u: _video_frames(Path(args.frames_root), u) for u in todo}
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    order = sorted(todo, key=lambda u: -frames[u])
    shards: list[list[str]] = [[] for _ in gpus]
    load = [0] * len(gpus)
    for u in order:
        i = load.index(min(load))
        shards[i].append(u)
        load[i] += frames[u]
    plan = {"graph_root": str(root), "frames_root": args.frames_root, "oom_retry": True,
            # slot 100+i keeps retry lanes distinct from the main lanes' names/markers
            "shards": [{"gpu": gpus[i], "slot": 100 + i, "uids": shards[i]} for i in range(len(gpus))]}
    plan_file = root / "plan_retry.json"
    plan_file.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    for i, shard in enumerate(plan["shards"]):
        if not shard["uids"]:
            continue
        pid = _spawn_supervisor(root, plan_file, i, f"retry_g{shard['gpu']}.log")
        print(f"[retry] gpu {shard['gpu']}: {len(shard['uids'])} videos ({load[i]} frames), supervisor pid {pid}")


def cmd_status(args: argparse.Namespace) -> None:
    root = Path(args.graph_root)
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    frames_root = Path(plan["frames_root"])
    built_frames = 0
    t_min, t_max = None, None
    print(f"plan: {plan['n_videos']} videos / {plan['total_frames']} frames, created {plan['created_at']}")
    for shard in plan["shards"]:
        name = _lane_name(shard)
        done = [u for u in shard["uids"] if _graph_exists(root, u)]
        for u in done:
            built_frames += _video_frames(frames_root, u)
            mt = _graph_json(root, u).stat().st_mtime
            t_min = mt if t_min is None else min(t_min, mt)
            t_max = mt if t_max is None else max(t_max, mt)
        state = "done" if (root / f"{name}.done").exists() else "running/pending"
        print(f"  {name}: {len(done):3d}/{len(shard['uids']):3d} videos  {state}")
    pct = 100 * built_frames / max(plan["total_frames"], 1)
    eta = ""
    if t_min is not None and t_max is not None and t_max > t_min and built_frames < plan["total_frames"]:
        rate = built_frames / (t_max - t_min)  # frames per second over the observed span
        eta = f", ~{(plan['total_frames'] - built_frames) / rate / 3600:.1f} h left at {rate:.1f} frames/s"
    print(f"overall: {built_frames}/{plan['total_frames']} frames ({pct:.1f}%){eta}")
    oom = sorted(u for u in _oom_recorded(root) if not _graph_exists(root, u))
    if oom:
        print(f"OOM-aborted, awaiting `retry`: {len(oom)} videos")
    pids_file = root / "PIDS"
    if pids_file.exists():
        alive = []
        for line in pids_file.read_text().splitlines():
            name, pid = line.split()
            try:
                os.kill(int(pid), 0)
                alive.append(name)
            except OSError:
                pass
        print(f"lanes with a live supervisor: {len(alive)}/{len(pids_file.read_text().splitlines())}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("plan")
    q.add_argument("--graph_root", required=True)
    q.add_argument("--uids_file", required=True)
    q.add_argument("--frames_root", default="/data/ywang/dataset/SpatialMemory/data_frames_1fps")
    q.add_argument("--gpus", default="0,1,2,3")
    q.add_argument("--lanes_per_gpu", type=int, default=3)
    q = sub.add_parser("launch")
    q.add_argument("--graph_root", required=True)
    q.add_argument("--force", action="store_true", help="relaunch lanes marked done as well")
    q = sub.add_parser("supervise")
    q.add_argument("--plan", required=True)
    q.add_argument("--shard", type=int, required=True)
    q = sub.add_parser("status")
    q.add_argument("--graph_root", required=True)
    q = sub.add_parser("retry")
    q.add_argument("--graph_root", required=True)
    q.add_argument("--frames_root", default="/data/ywang/dataset/SpatialMemory/data_frames_1fps")
    q.add_argument("--gpus", default="0,1,2,3")
    args = p.parse_args()
    {"plan": cmd_plan, "launch": cmd_launch, "supervise": cmd_supervise, "status": cmd_status, "retry": cmd_retry}[args.cmd](args)


if __name__ == "__main__":
    main()
