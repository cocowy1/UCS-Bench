#!/usr/bin/env python3
"""Rebuild UCS-Bench scene graphs with SCAL3R as the depth + pose backend.

Stage 1 runs SCAL3R once per video (it aligns its 60-frame blocks itself with a
Sim(3) pose graph over the overlaps, plus loop closure), stage 2 builds the
graph from that result with the detector, segmenter, tracker and mapping of the
DA3 graphs (``tools/build_graphs_scal3r.py``), so the two graph sets differ in
geometry and in nothing else.

    python tools/scal3r_run_video.py --uids_file uids.txt \\
        --out_root runs/ucsbench_scal3r_pass1 --graph_root runs/ucsbench_scal3r_graphs --gpus 0,1,2,3

Per video: ``<out_root>/<uid>/scal3r_output/`` (``mat.txt``, ``intri.yml``,
``depths/``), ``<graph_root>/<uid>/directme_mapping_run/scene_graph.json`` and
``SCAL3R_OK`` / ``SCAL3R_FAIL`` markers, so the command is resumable. The uids
file is re-read while the scheduler runs: videos may be added to it or queued
ones removed (their order is the priority), a ``STOP`` file in
``--out_root`` starts nothing new and lets it exit once the running videos are
done, and the files ``--out_root``/``EXCLUDE_GPUS`` (temporary, written by the QA
evaluator for the GPU it takes) and ``--out_root``/``KEEP_FREE`` (by hand) keep
new jobs off the GPUs they list.
The jobs run in their own sessions, so a scheduler that is killed leaves them
running and its successor adopts them.

Sharing the GPUs. What a job needs does not depend on how much is free: a
16:9 video needs about 16 GB whatever its length (the loop-closure refinement
peaks at 12.8 GB of allocations; streaming the block states through
``--offload_dir`` keeps the state bounded for long videos but does not lower
that peak, it only costs time), a portrait frame has three times the tokens of
a 16:9 one. Three things keep the other processes on the GPU safe:

* A job starts only when its need fits on top of what every other process
  there may grow to: a Qwen3-VL evaluation lane, for instance, is counted at
  30 GB (``allowed_gb``).
* The job's PyTorch allocator is capped below what was reserved for it
  (``tools/scal3r_gpu_cap``), so if the estimate is too low it is the job that
  gets the out-of-memory error, never a neighbour. The job is then requeued
  with a larger reservation.
* A job whose GPU filled up after it started (another process came) is
  evicted and requeued (``evict_stale``); a GPU such processes used in the
  last half hour is counted as if they were still there, so that we stop
  starting jobs there only to evict them minutes later.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable

# Measured on A100-80GB with the default block size (60 frames, 30 overlap),
# for a 16:9 frame (740 tokens): 12.8 GB of PyTorch allocations at the peak
# (the loop-closure refinement; the same for 150 and 158 frames, in either mode),
# 13.5 GB for the whole process with expandable segments.
BASE_GPU_GB = 5.5       # weights + CUDA context
FORWARD_GPU_GB = 10.8   # one block's forward, loop-closure refinement and decoders
STATE_GPU_GB_PER_BLOCK = 1.25  # each further block whose state stays on the GPU (size of a streamed block)
TOKEN_EXPONENT = 1.1     # the peak grows a little faster than the tokens of a frame
MEM_EXTRA_MAX_GB = 10.0  # keep the states on the GPU only while they cost less than this
REFERENCE_TOKENS = 740
CAP_OVERHEAD_GB = 1.5   # context, library workspaces and allocator slack outside the cap (measured: 0.7)
OFFLOAD_GB_PER_BLOCK = 1.25    # streamed states, per block, on --offload_dir
LOOP_BLOCKS_FRACTION = 0.25    # loop-closure blocks are only known after detection
MAX_LOOP_BLOCKS_EST = 16
SECONDS_PER_BLOCK = 40.0       # in memory, a 16:9 block, GPU to ourselves
SECONDS_PER_BLOCK_STREAMED = 60.0
PASS2_GPU_GB = 6.0             # YOLO-World + SAM 2 while the graph is built
# A UCS-Bench evaluation lane (Qwen3-VL-8B) grows from 0 to 22-25 GB in its first two minutes and then
# slowly to at most 28.6 GiB; it has no other peak (14 starts watched, two of them second by second).
TENANT_GB = {"run_eval_pinned.py": (30.0, 31.0)}  # other processes we know: (steady state, peak)
SAFETY_GB = 1.5
STRANGER_MEMORY_S = 1800.0  # a GPU strangers used in the last half hour is counted as still theirs
EVICT_MARGIN_GB = 1.0
OOM_BUMP_GB = 2.0


def n_blocks(n_frames: int, block: int, overlap: int) -> int:
    if n_frames <= block:
        return 1
    return 1 + (n_frames - block + (block - overlap) - 1) // (block - overlap)


def est_blocks_total(n_frames: int, block: int, overlap: int) -> int:
    nb = n_blocks(n_frames, block, overlap)
    return nb + min(MAX_LOOP_BLOCKS_EST, round(nb * LOOP_BLOCKS_FRACTION))


def frame_tokens(image_path: Path, proc_max_size: int = 518, align: int = 14) -> int:
    """Tokens of SCAL3R's processed frame (mirrors its ``determine_target_size``)."""
    from PIL import Image

    with Image.open(image_path) as im:
        width, height = im.size
    target_h = int(height / width * proc_max_size)
    target_h = max(align, target_h // align * align)
    target_w = max(align, proc_max_size // align * align)
    return (target_h // align) * (target_w // align)


def est_gpu_gb(mode: str, n_frames: int, tokens: int, block: int, overlap: int, extra_gb: float = 0.0) -> float:
    ratio = tokens / REFERENCE_TOKENS
    peak = BASE_GPU_GB + FORWARD_GPU_GB * ratio**TOKEN_EXPONENT
    if mode == "stream":
        return peak + extra_gb
    return peak + STATE_GPU_GB_PER_BLOCK * ratio**0.5 * (est_blocks_total(n_frames, block, overlap) - 1) + extra_gb


def alloc_cap_gb(mode: str, n_frames: int, tokens: int, block: int, overlap: int, extra_gb: float = 0.0) -> float:
    return est_gpu_gb(mode, n_frames, tokens, block, overlap, extra_gb) - CAP_OVERHEAD_GB


def est_offload_gb(n_frames: int, tokens: int, block: int, overlap: int) -> float:
    return OFFLOAD_GB_PER_BLOCK * (tokens / REFERENCE_TOKENS) ** 0.5 * est_blocks_total(n_frames, block, overlap)


def est_seconds(mode: str, n_frames: int, tokens: int, block: int, overlap: int) -> float:
    per_block = SECONDS_PER_BLOCK_STREAMED if mode == "stream" else SECONDS_PER_BLOCK
    return est_blocks_total(n_frames, block, overlap) * per_block * (tokens / REFERENCE_TOKENS) ** 1.5


def nvidia(args: list[str]) -> str:
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True).stdout


def gpu_free_gb(gpu: str) -> float:
    return float(nvidia(["--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", gpu]).strip()) / 1024


def process_parent(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/status") as fh:
            return next(int(line.split()[1]) for line in fh if line.startswith("PPid:"))
    except (OSError, StopIteration):
        return None


def is_descendant(pid: int, ancestor: int) -> bool:
    seen = 0
    while pid > 1 and seen < 64:
        if pid == ancestor:
            return True
        pid = process_parent(pid) or 0
        seen += 1
    return False


def descendants(root: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            parent = process_parent(int(entry))
            if parent is not None:
                children.setdefault(parent, []).append(int(entry))
    out, stack = [], [root]
    while stack:
        for child in children.get(stack.pop(), []):
            out.append(child)
            stack.append(child)
    return out


def kill_tree(pid: int) -> None:
    for p in [pid, *descendants(pid)]:
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass


_tenants_cache: dict[str, tuple[float, float, list[tuple[float, float]]]] = {}
_strangers_seen: dict[str, tuple[float, float]] = {}  # GPU -> (when a process we do not know was last seen, how big)


def tenant_kind(pid: int) -> str | None:
    """The ``TENANT_GB`` key for a process, if it is one we know."""
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
    except OSError:
        return None
    return next((key for key in TENANT_GB if key in cmdline), None)


def tenant_growth(pid: int, used: float, kind: str | None = None) -> tuple[float, float]:
    """``(steady state GB, peak GB)`` assumed for another process on the GPU: what we know about its kind, else half as much again."""
    steady, peak = TENANT_GB[kind or tenant_kind(pid)] if kind or tenant_kind(pid) else (used, used * 1.5 + 0.5)
    return max(used, steady), max(used, peak)


def gpu_tenants(gpu: str, root_pid: int, max_age_s: float = 5.0) -> tuple[float, list[tuple[float, float]]]:
    """``(total GB, [(steady state GB, peak GB)])`` of everything but us on the GPU (asked of nvidia-smi at most every ``max_age_s``).

    A process we do not know comes and goes as it pleases, so a GPU that saw one in the
    last ``STRANGER_MEMORY_S`` is counted as if one of the largest size seen were still there:
    a job of ours started in the gap would only be evicted when the next one comes.
    """
    cached = _tenants_cache.get(gpu)
    if cached is not None and time.time() - cached[0] < max_age_s:
        return cached[1], cached[2]
    total = float(nvidia(["--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", gpu]).strip()) / 1024
    tenants: list[tuple[float, float]] = []
    strangers = 0.0
    for line in nvidia(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits", "-i", gpu]).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            pid, used = int(parts[0]), float(parts[1]) / 1024
        except ValueError:
            continue
        if is_descendant(pid, root_pid):  # our own jobs are covered by what was reserved for them
            continue
        kind = tenant_kind(pid)
        if kind is None:
            strangers = max(strangers, used)
        tenants.append(tenant_growth(pid, used, kind))
    now = time.time()
    seen = _strangers_seen.get(gpu)
    if strangers > 0:
        _strangers_seen[gpu] = (now, strangers)  # the last one's size is what we assume until it is forgotten
    elif seen and now - seen[0] < STRANGER_MEMORY_S:
        tenants.append((seen[1], seen[1] * 1.5 + 0.5))
    _tenants_cache[gpu] = (now, total, tenants)
    return total, tenants


def allowed_gb(gpu: str, running: list, root_pid: int) -> float:
    """Memory we may use on a GPU: what is free, minus the growth every other process may have.

    A process we know nothing about is assumed to grow by half; a known one sits
    at its steady state and may touch its peak, but only one of them does at a
    time. nvidia-smi's 80 GB for the card include about 0.85 GiB the driver keeps.
    """
    total, tenants = gpu_tenants(gpu, root_pid)
    reserved_by_us = sum(j.reserved_gpu_gb for j in running if j.gpu == gpu)
    if not tenants:
        return total - SAFETY_GB - reserved_by_us
    steady = [t[0] for t in tenants]
    worst = max(sum(steady), max(t[1] + sum(s for i, s in enumerate(steady) if i != k) for k, t in enumerate(tenants)))
    return total - SAFETY_GB - worst - reserved_by_us


def dir_size_gb(path: Path) -> float:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total / 2**30


def excluded_gpus(out_root) -> set[str]:
    """GPUs listed in ``<out_root>/EXCLUDE_GPUS`` or ``<out_root>/KEEP_FREE`` (one index a line): we start nothing there.

    ``EXCLUDE_GPUS`` is for whoever needs a GPU for a while (the QA evaluator writes
    the GPU it takes and removes it when done); ``KEEP_FREE`` is kept by hand.
    """
    excluded: set[str] = set()
    for name in ("EXCLUDE_GPUS", "KEEP_FREE"):
        path = Path(out_root) / name
        if path.exists():
            excluded |= {line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")}
    return excluded


def frame_paths(frames_root: Path, uid: str) -> list[Path]:
    return sorted((frames_root / uid).glob("*.png"))


class AdoptedProcess:
    """A job an earlier scheduler started; its exit status is unknown, the outputs decide."""

    def __init__(self, pid: int):
        self.pid = pid

    def poll(self):
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return 0
        return None


@dataclass
class Job:
    uid: str
    gpu: str
    mode: str
    proc: object
    out_dir: Path
    offload_dir: Path | None
    reserved_gpu_gb: float
    reserved_offload_gb: float
    n_frames: int
    attempts: int = 0
    extra_gb: float = 0.0
    stage: str = "pass1"
    t0: float = field(default_factory=time.time)
    peak_gpu_gb: float = 0.0
    pass1_seconds: float = 0.0
    pass1_peak_gpu_gb: float = 0.0
    peak_offload_gb: float = 0.0
    _last_offload_sample: float = 0.0
    _pid_cache: dict[int, bool] = field(default_factory=dict)

    def poll_memory(self) -> None:
        out = nvidia(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits", "-i", self.gpu])
        used = 0.0
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 2:
                continue
            try:
                pid, mib = int(parts[0]), float(parts[1])
            except ValueError:
                continue
            mine = self._pid_cache.get(pid)
            if mine is None:
                mine = is_descendant(pid, self.proc.pid)
                self._pid_cache[pid] = mine
            if mine:
                used += mib / 1024
        self.peak_gpu_gb = max(self.peak_gpu_gb, used)
        now = time.time()
        if self.offload_dir is not None and now - self._last_offload_sample > 15:
            self._last_offload_sample = now
            if self.offload_dir.is_dir():
                self.peak_offload_gb = max(self.peak_offload_gb, dir_size_gb(self.offload_dir))


def validate_output(result_dir: Path, frames: list[Path]) -> dict:
    """Check a SCAL3R result against the frames it was run on."""
    import numpy as np

    mat = np.loadtxt(result_dir / "mat.txt")
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    n = len(frames)
    problems = []
    if mat.shape != (n, 16):
        problems.append(f"mat.txt has shape {mat.shape}, expected ({n}, 16)")
    depths = sorted((result_dir / "depths").glob("*.exr")) if (result_dir / "depths").is_dir() else []
    if len(depths) != n:
        problems.append(f"{len(depths)} depth maps, expected {n}")
    manifest = result_dir / "runtime" / "image_manifest.txt"
    if manifest.exists():
        names = [Path(line).name for line in manifest.read_text().splitlines() if line.strip()]
        if names != [p.name for p in frames]:
            problems.append("image_manifest.txt does not list the frames in order")
    else:
        problems.append("runtime/image_manifest.txt is missing")
    if mat.shape[1] == 16 and not np.all(np.isfinite(mat)):
        problems.append("mat.txt contains non-finite values")
    runtime_json = result_dir / "runtime" / "runtime.json"
    runtime = json.loads(runtime_json.read_text()) if runtime_json.exists() else {}
    if problems:
        raise ValueError("; ".join(problems))
    return {"n_frames": n, "scal3r_seconds": runtime.get("time"), "scal3r_peak_allocated_gb": runtime.get("memory")}


def _open_log(path: Path, cmd: list[str]):
    log = open(path, "w")
    log.write(" ".join(cmd) + "\n")
    log.flush()
    return log


def job_env(gpu: str, workers: int, alloc_cap_gb: float | None = None) -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS=str(workers), MKL_NUM_THREADS=str(workers),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    paths = [str(REPO)] + ([str(REPO / "tools" / "scal3r_gpu_cap")] if alloc_cap_gb is not None else [])
    env["PYTHONPATH"] = os.pathsep.join(paths + [p for p in [os.environ.get("PYTHONPATH", "")] if p])
    env.pop("DIRECTME_CUDA_ALLOC_CAP_GB", None)
    if alloc_cap_gb is not None:
        env["DIRECTME_CUDA_ALLOC_CAP_GB"] = f"{alloc_cap_gb:.2f}"
    return env


def spawn(cmd: list[str], env: dict, log_path: Path):
    """A job in its own session: it outlives the scheduler, which restarts and adopts it."""
    with _open_log(log_path, cmd) as log:
        return subprocess.Popen(cmd, cwd=str(REPO), env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)


def launch(uid: str, gpu: str, mode: str, args, frames: list[Path], tokens: int, attempts: int, extra_gb: float) -> Job:
    video_dir = Path(args.out_root) / uid
    result_dir = video_dir / "scal3r_output"
    if result_dir.exists():
        shutil.rmtree(result_dir)
    for marker in ("SCAL3R_OK", "SCAL3R_FAIL", "SCAL3R_RUNNING"):
        (video_dir / marker).unlink(missing_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    offload_dir = Path(args.offload_root) / uid if mode == "stream" else None
    if offload_dir is not None and offload_dir.exists():
        shutil.rmtree(offload_dir)

    cmd = [
        PY, "-m", "scal3r.run",
        "--input_dir", str(frames[0].parent),
        "--output_dir", str(result_dir),
        "--tag", f"directme_{uid}",
        "--config", str(args.scal3r_config),
        "--checkpoint", str(args.scal3r_checkpoint),
        "--device", "cuda",
        "--save_dpt", "1", "--save_xyz", "0",
        "--block_size", str(args.block_size), "--overlap_size", str(args.overlap_size),
        "--preprocess_workers", str(args.workers), "--pgo_workers", str(args.workers),
    ]
    if mode == "stream":
        cmd += ["--streaming_state", "1", "--offload_dir", str(offload_dir)]
    cmd += list(args.scal3r_args)
    env = job_env(gpu, args.workers, alloc_cap_gb(mode, len(frames), tokens, args.block_size, args.overlap_size, extra_gb))
    proc = spawn(cmd, env, video_dir / "scal3r_run.log")
    (video_dir / "SCAL3R_RUNNING").write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} gpu={gpu} mode={mode} pid={proc.pid}\n")
    return Job(
        uid=uid, gpu=gpu, mode=mode, proc=proc, out_dir=result_dir, offload_dir=offload_dir,
        reserved_gpu_gb=est_gpu_gb(mode, len(frames), tokens, args.block_size, args.overlap_size, extra_gb),
        reserved_offload_gb=est_offload_gb(len(frames), tokens, args.block_size, args.overlap_size) if mode == "stream" else 0.0,
        n_frames=len(frames), attempts=attempts, extra_gb=extra_gb,
    )


def _enter_pass2(job: Job, pid: int) -> None:
    job.stage = "pass2"
    job.t0 = time.time()
    job.peak_gpu_gb = 0.0
    job.offload_dir = None
    job.reserved_gpu_gb = PASS2_GPU_GB
    job.reserved_offload_gb = 0.0
    job._pid_cache.clear()
    (job.out_dir.parent / "SCAL3R_RUNNING").write_text(
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} pass2 gpu={job.gpu} pid={pid}\n")


def start_pass2(job: Job, args) -> None:
    """Graph building for a finished SCAL3R result, on the GPU the result was made on."""
    video_dir = Path(args.out_root) / job.uid
    cmd = [PY, str(REPO / "tools" / "build_graphs_scal3r.py"), "--uids", job.uid,
           "--pass1_root", args.out_root, "--graph_root", args.graph_root,
           "--frames_root", args.frames_root, "--perception_device", "cuda", "--oom_policy", "abort"]
    cmd += list(args.pass2_args)
    proc = spawn(cmd, job_env(job.gpu, args.workers), video_dir / "pass2_build.log")
    job.proc = proc
    _enter_pass2(job, proc.pid)


def adopt_running(args, frames_of: dict, tokens_of: dict) -> list:
    """Take over the jobs a killed scheduler left running."""
    running: list[Job] = []
    for marker in sorted(Path(args.out_root).glob("*/SCAL3R_RUNNING")):
        text = marker.read_text()
        pid = int(re.search(r"pid=(\d+)", text).group(1))
        if AdoptedProcess(pid).poll() is not None:
            marker.unlink()  # nothing runs under our lock: the marker is debris
            continue
        uid = marker.parent.name
        gpu = re.search(r"gpu=(\S+)", text).group(1)
        mode_match = re.search(r"mode=(\S+)", text)
        mode = mode_match.group(1) if mode_match else "mem"
        job = Job(uid=uid, gpu=gpu, mode=mode, proc=AdoptedProcess(pid), out_dir=Path(args.out_root) / uid / "scal3r_output",
                  offload_dir=Path(args.offload_root) / uid if mode == "stream" else None,
                  reserved_gpu_gb=est_gpu_gb(mode, len(frames_of[uid]), tokens_of[uid], args.block_size, args.overlap_size),
                  reserved_offload_gb=est_offload_gb(len(frames_of[uid]), tokens_of[uid], args.block_size, args.overlap_size) if mode == "stream" else 0.0,
                  n_frames=len(frames_of[uid]))
        if "pass2" in text:
            job.reserved_gpu_gb, job.reserved_offload_gb, job.offload_dir = PASS2_GPU_GB, 0.0, None
            _enter_pass2(job, pid)
        print(f"[adopt] {uid}: still running ({job.stage}, pid {pid}, GPU {gpu})", flush=True)
        running.append(job)
    return running


def discard(job: Job, args) -> None:
    """Kill a job and remove what it left: its partial SCAL3R result and streamed states."""
    kill_tree(job.proc.pid)
    (job.out_dir.parent / "SCAL3R_RUNNING").unlink(missing_ok=True)
    if job.stage == "pass1":
        shutil.rmtree(job.out_dir, ignore_errors=True)
    if job.offload_dir is not None:
        shutil.rmtree(job.offload_dir, ignore_errors=True)


def evict_stale(running: list, todo: list, args) -> int:
    """Kill our jobs whose GPU no longer has room for them (other processes came since); returns how many.

    The youngest job on the GPU goes first: it is the one whose work is worth least.
    """
    evicted = 0
    for gpu in sorted({j.gpu for j in running}):
        while True:  # every job on the GPU is short of the same amount, so drop jobs until all of them fit
            mine = sorted((j for j in running if j.gpu == gpu and j.proc.poll() is None), key=lambda j: j.t0)
            if not mine:
                break
            reserved = sum(j.reserved_gpu_gb for j in mine)
            room = allowed_gb(gpu, [], os.getpid())  # with nothing of ours on the GPU
            if room - reserved >= -EVICT_MARGIN_GB:
                break
            victim = mine[-1]
            discard(victim, args)
            running.remove(victim)
            if victim.stage == "pass1":
                todo.insert(0, {"uid": victim.uid, "pass1_done": False, "force_stream": victim.mode == "stream",
                                "attempts": victim.attempts, "extra_gb": victim.extra_gb})
            else:
                todo.insert(0, {"uid": victim.uid, "pass1_done": True, "force_stream": False, "attempts": 0, "extra_gb": 0.0})
            evicted += 1
            print(f"[evict] {victim.uid}: only {room:.1f} GB on GPU {gpu} for {len(mine)} job(s) reserving {reserved:.1f} GB; "
                  f"requeued after {(time.time() - victim.t0) / 60:.0f} min", flush=True)
    return evicted


def reap(running: list[Job], args, frames_of: dict, todo: list[dict], done: list[str], failed: list[str]) -> int:
    """Collect finished jobs; returns how many finished."""
    finished = 0
    for j in list(running):
        rc = j.proc.poll()
        if rc is None:
            j.poll_memory()
            continue
        finished += 1
        video_dir = Path(args.out_root) / j.uid
        if j.stage == "pass2":
            running.remove(j)
            (video_dir / "SCAL3R_RUNNING").unlink(missing_ok=True)
            built = (Path(args.graph_root) / j.uid / "directme_mapping_run" / "BUILD_OK").exists()
            if built:
                done.append(j.uid)
                print(f"[ok] {j.uid}: graph built in {time.time() - j.t0:.0f} s (GPU peak {j.peak_gpu_gb:.1f} GB) -> "
                      f"{Path(args.graph_root) / j.uid}", flush=True)
            else:
                failed.append(j.uid)
                (video_dir / "SCAL3R_FAIL").write_text(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')} pass2 rc={rc}\n"
                    + "\n".join((video_dir / "pass2_build.log").read_text(errors="ignore").splitlines()[-40:]) + "\n")
                print(f"[FAIL] {j.uid}: graph building failed (rc={rc}); see {video_dir / 'pass2_build.log'}", flush=True)
            continue

        if j.offload_dir is not None and j.offload_dir.exists():
            shutil.rmtree(j.offload_dir, ignore_errors=True)
        j.pass1_seconds = time.time() - j.t0
        j.pass1_peak_gpu_gb = j.peak_gpu_gb
        log_text = (video_dir / "scal3r_run.log").read_text(errors="ignore")
        try:
            if rc != 0:
                raise RuntimeError(f"scal3r.run exited with code {rc}")
            stats = validate_output(j.out_dir, frames_of[j.uid])
        except Exception as exc:  # noqa: BLE001 - recorded; the lane moves on
            running.remove(j)
            (video_dir / "SCAL3R_RUNNING").unlink(missing_ok=True)
            oom = "out of memory" in log_text.lower() or "outofmemoryerror" in log_text.lower()
            if oom and j.attempts < args.max_oom_retries:
                # In memory the states may be what did not fit; streamed, the job simply needs more than its cap.
                extra = 0.0 if j.mode == "mem" else j.extra_gb + OOM_BUMP_GB
                print(f"[retry] {j.uid}: out of memory in {j.mode} mode (peak {j.peak_gpu_gb:.1f} GB on GPU {j.gpu}, "
                      f"allocator capped at {j.reserved_gpu_gb - CAP_OVERHEAD_GB:.1f} GB); requeued streamed with "
                      f"{extra:.0f} GB more", flush=True)
                todo.insert(0, {"uid": j.uid, "pass1_done": False, "force_stream": True, "attempts": j.attempts + 1,
                                "extra_gb": extra})
            else:
                failed.append(j.uid)
                (video_dir / "SCAL3R_FAIL").write_text(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')} rc={rc} mode={j.mode} gpu={j.gpu}\n{exc}\n\n"
                    + "\n".join(log_text.splitlines()[-40:]) + "\n")
                print(f"[FAIL] {j.uid}: {exc} (see {video_dir / 'scal3r_run.log'})", flush=True)
            continue
        rec = {"uid": j.uid, "gpu": j.gpu, "mode": j.mode, "seconds": round(j.pass1_seconds),
               "reserved_gpu_gb": round(j.reserved_gpu_gb, 2), "alloc_cap_gb": round(j.reserved_gpu_gb - CAP_OVERHEAD_GB, 2),
               "peak_gpu_gb": round(j.pass1_peak_gpu_gb, 2), "peak_offload_gb": round(j.peak_offload_gb, 2), **stats}
        (video_dir / "SCAL3R_OK").write_text(json.dumps(rec) + "\n")
        torch_peak = stats.get("scal3r_peak_allocated_gb")
        print(f"[ok] {j.uid}: SCAL3R on {j.n_frames} frames in {rec['seconds']} s ({j.mode}, GPU peak {rec['peak_gpu_gb']} GB, "
              f"PyTorch peak {torch_peak:.2f} GB)" if torch_peak is not None else
              f"[ok] {j.uid}: SCAL3R on {j.n_frames} frames in {rec['seconds']} s ({j.mode}, GPU peak {rec['peak_gpu_gb']} GB)",
              flush=True)
        item = {"uid": j.uid, "pass1_done": True, "force_stream": False, "attempts": 0, "extra_gb": 0.0}
        if args.graph_root and allowed_gb(j.gpu, [o for o in running if o is not j], os.getpid()) >= PASS2_GPU_GB:
            start_pass2(j, args)
        else:
            running.remove(j)
            (video_dir / "SCAL3R_RUNNING").unlink(missing_ok=True)
            if args.graph_root:
                todo.insert(0, item)  # the GPU filled up while SCAL3R ran: build the graph later
                print(f"[defer] {j.uid}: graph building waits for room on GPU {j.gpu}", flush=True)
            else:
                done.append(j.uid)
    return finished


def place(running: list[Job], todo: list[dict], args, frames_of: dict, tokens_of: dict) -> int:
    """Start queued videos while a GPU has room for them; returns how many started."""
    if len(running) >= args.max_jobs:  # the CPU is shared too: preprocessing, PGO and the graph build want cores
        return 0
    gpus = [g for g in (g.strip() for g in args.gpus.split(",")) if g and g not in excluded_gpus(args.out_root)]
    started = 0
    for item in list(todo):
        uid = item["uid"]
        n, tokens, extra = len(frames_of[uid]), tokens_of[uid], item.get("extra_gb", 0.0)
        need = {mode: est_gpu_gb(mode, n, tokens, args.block_size, args.overlap_size, extra) for mode in ("mem", "stream")}
        offload_need = est_offload_gb(n, tokens, args.block_size, args.overlap_size)
        offload_used = sum(j.reserved_offload_gb for j in running)
        for g in sorted(gpus, key=lambda g: -allowed_gb(g, running, os.getpid())):
            if sum(1 for j in running if j.gpu == g) >= args.lanes_per_gpu:
                continue
            avail = allowed_gb(g, running, os.getpid())
            if item.get("pass1_done"):
                if not args.graph_root or avail < PASS2_GPU_GB:
                    continue
                job = Job(uid=uid, gpu=g, mode="mem", proc=None, out_dir=Path(args.out_root) / uid / "scal3r_output",
                          offload_dir=None, reserved_gpu_gb=PASS2_GPU_GB, reserved_offload_gb=0.0, n_frames=n)
                start_pass2(job, args)
                running.append(job)
                todo.remove(item)
                started += 1
                print(f"[start] {uid}: graph from the existing SCAL3R result on GPU {g} ({avail:.1f} GB available)", flush=True)
                break
            if not item["force_stream"] and need["mem"] <= avail and need["mem"] - need["stream"] <= MEM_EXTRA_MAX_GB:
                mode = "mem"
            elif need["stream"] <= avail:
                mode = "stream"
            else:
                continue
            if mode == "stream" and offload_used + offload_need > args.max_offload_gb:
                continue
            running.append(launch(uid, g, mode, args, frames_of[uid], tokens, item["attempts"], extra))
            todo.remove(item)
            started += 1
            print(f"[start] {uid}: {n} frames on GPU {g}, {mode} mode (reserved {need[mode]:.1f} GB of {avail:.1f} GB "
                  f"available, allocator capped at {need[mode] - CAP_OVERHEAD_GB:.1f} GB, "
                  f"~{est_seconds(mode, n, tokens, args.block_size, args.overlap_size) / 60:.0f} min)", flush=True)
            break
    return started


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--uids_file", required=True, help="one video uid per line, in priority order; re-read while running")
    p.add_argument("--out_root", required=True, help="writes <out_root>/<uid>/scal3r_output and status markers")
    p.add_argument("--graph_root", default="", help="also build each scene graph here as soon as its SCAL3R result is done")
    p.add_argument("--frames_root", default="data/UCS-Bench/data_frames_1fps")
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--lanes_per_gpu", type=int, default=2)
    p.add_argument("--max_jobs", type=int, default=8, help="our jobs running at the same time on all GPUs (CPU is shared too)")
    p.add_argument("--max_offload_gb", type=float, default=260.0,
                   help="cap on the streamed states of all running jobs together (they live in RAM)")
    p.add_argument("--offload_root", default="/dev/shm/directme_scal3r_offload")
    p.add_argument("--block_size", type=int, default=60)
    p.add_argument("--overlap_size", type=int, default=30)
    p.add_argument("--workers", type=int, default=4, help="CPU threads per job (preprocessing, PGO, BLAS)")
    p.add_argument("--scal3r_config", default=str(REPO / "configs/scal3r/scal3r.yaml"))
    p.add_argument("--scal3r_checkpoint", default=str(REPO / "ckpts/scal3r/scal3r.pt"))
    p.add_argument("--scal3r_args", default="", help='extra arguments for scal3r.run, as one string: e.g. "--use_xyz_align 1"')
    p.add_argument("--pass2_args", default="", help="extra arguments for tools/build_graphs_scal3r.py, as one string")
    p.add_argument("--max_oom_retries", type=int, default=2)
    p.add_argument("--poll_s", type=float, default=10.0)
    p.add_argument("--dry_run", action="store_true", help="print the plan (frames, blocks, memory, time) and exit")
    args = p.parse_args()
    args.scal3r_args = shlex.split(args.scal3r_args)
    args.pass2_args = shlex.split(args.pass2_args)

    def read_uids() -> list[str]:
        return [u.strip() for u in Path(args.uids_file).read_text().splitlines() if u.strip() and not u.startswith("#")]

    frames_of, tokens_of = {}, {}

    def know(uid: str) -> None:
        if uid not in frames_of:
            frames_of[uid] = frame_paths(Path(args.frames_root), uid)
            tokens_of[uid] = frame_tokens(frames_of[uid][0]) if frames_of[uid] else 0

    uids = read_uids()
    for u in uids:
        know(u)
    missing = [u for u in uids if not frames_of[u]]
    if missing:
        sys.exit(f"no frames for: {missing}")

    if args.dry_run:
        tot_f = tot_h = 0.0
        print(f"{'uid':44s} {'frames':>6s} {'tokens':>6s} {'blocks':>6s} {'~+loops':>7s} {'GPU mem':>8s} {'GPU strm':>8s} "
              f"{'offload':>8s} {'h(mem)':>7s} {'h(strm)':>7s}")
        for u in uids:
            n, t = len(frames_of[u]), tokens_of[u]
            b = n_blocks(n, args.block_size, args.overlap_size)
            bt = est_blocks_total(n, args.block_size, args.overlap_size)
            tot_f += n
            tot_h += est_seconds("mem", n, t, args.block_size, args.overlap_size) / 3600
            print(f"{u:44s} {n:6d} {t:6d} {b:6d} {bt - b:7d} {est_gpu_gb('mem', n, t, args.block_size, args.overlap_size):7.1f}G "
                  f"{est_gpu_gb('stream', n, t, args.block_size, args.overlap_size):7.1f}G "
                  f"{est_offload_gb(n, t, args.block_size, args.overlap_size):7.1f}G "
                  f"{est_seconds('mem', n, t, args.block_size, args.overlap_size) / 3600:7.2f} "
                  f"{est_seconds('stream', n, t, args.block_size, args.overlap_size) / 3600:7.2f}")
        print(f"TOTAL {len(uids)} videos, {int(tot_f)} frames: ~{tot_h:.1f} h in memory on one GPU, 1.5x that streamed")
        return

    Path(args.out_root).mkdir(parents=True, exist_ok=True)
    # One scheduler per output root; a second one would rebuild running videos.
    lock = open(Path(args.out_root) / "SCHEDULER.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"another scheduler already works on {args.out_root}")

    # The jobs are in their own sessions: a scheduler that is told to stop leaves them to its successor.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))

    done: list[str] = []
    failed: list[str] = []
    attempted: set[str] = set()

    def enqueue(uid: str) -> None:
        video_dir = Path(args.out_root) / uid
        if args.graph_root and (Path(args.graph_root) / uid / "directme_mapping_run" / "BUILD_OK").exists():
            if uid not in attempted:
                print(f"[skip] {uid}: graph exists", flush=True)
        elif (video_dir / "SCAL3R_OK").exists():
            if args.graph_root:
                todo.append({"uid": uid, "pass1_done": True, "force_stream": False, "attempts": 0, "extra_gb": 0.0})
            elif uid not in attempted:
                print(f"[skip] {uid}: SCAL3R_OK exists", flush=True)
        else:
            todo.append({"uid": uid, "pass1_done": False, "force_stream": False, "attempts": 0, "extra_gb": 0.0})
        attempted.add(uid)

    todo: list[dict] = []
    running = adopt_running(args, frames_of, tokens_of)
    running_uids = {j.uid for j in running}
    for u in uids:
        if u not in running_uids:
            enqueue(u)
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    t_start = time.time()
    print(f"[plan] {len(uids)} videos on GPUs {gpus}, {args.lanes_per_gpu} lane(s) per GPU, at most {args.max_jobs} at a time, "
          f"extra scal3r args {args.scal3r_args}, graphs -> {args.graph_root or 'not built'}", flush=True)
    last_log = time.time()

    while todo or running:
        if (Path(args.out_root) / "STOP").exists():
            todo.clear()  # finish the running videos, start nothing new
        else:  # the uids file may have changed: new videos are queued, removed ones dropped
            current = read_uids()
            for u in current:
                know(u)
                if u not in attempted and u not in running_uids:
                    enqueue(u)
            todo[:] = [item for item in todo if item["uid"] in current]
            order = {uid: k for k, uid in enumerate(current)}  # the file's order is the priority, retries included
            todo.sort(key=lambda item: order[item["uid"]])
        evicted = evict_stale(running, todo, args)
        if evicted == 0 and reap(running, args, frames_of, todo, done, failed) == 0:
            place(running, todo, args, frames_of, tokens_of)
        running_uids = {j.uid for j in running}
        if time.time() - last_log >= 300:
            last_log = time.time()
            parts = [f"{j.uid[:26]}@{j.gpu}:{j.stage}:{j.mode[0]} {(time.time() - j.t0) / 60:.0f}min {j.peak_gpu_gb:.1f}G"
                     f"/r{j.reserved_gpu_gb:.0f}G" + (f"/shm{j.peak_offload_gb:.0f}G" if j.offload_dir else "") for j in running]
            print(f"[{time.strftime('%H:%M:%S')}] ok {len(done)} failed {len(failed)} queued {len(todo)} | "
                  f"{'; '.join(parts) or '-'} | allowed "
                  + " ".join(f"{g}:{allowed_gb(g, running, os.getpid()):.0f}G" for g in gpus), flush=True)
        time.sleep(args.poll_s)

    hours = (time.time() - t_start) / 3600
    print(f"[done] {len(done)} ok, {len(failed)} failed in {hours:.2f} h; failed: {failed}", flush=True)


if __name__ == "__main__":
    main()
