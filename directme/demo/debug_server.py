#!/usr/bin/env python3
"""Interactive DirectMe debugging workbench backend.

Serves the UCS-Bench evaluation records, the scene graphs they were produced
from, the original video frames, and — most importantly for debugging — the
same per-question evidence preparation the evaluator uses (query parsing,
scene-graph retrieval, prior text and the final VLM prompt). The frontend in
``directme/demo/web/workbench.html`` consumes these endpoints.

The service is deliberately read-only over the evaluation artifacts. It never
writes a scene graph or an evaluation result, so it can run while other GPU
jobs own the repository.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from directme.eval.eval_ucsbench import (
    find_graph_for_uid,
    load_graph,
    prepare_question_evidence,
    strip_mcq_uid,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_ROOT = REPO_ROOT / "ucsbench_output"
DEFAULT_GRAPH_ROOT = REPO_ROOT / "runs/ucsbench_perception_graphs"
DEFAULT_FRAMES_ROOT = Path("data/UCS-Bench/data_frames_1fps")
# Older evaluations record graph paths under this sibling checkout root.
DEFAULT_EXTRA_GRAPH_ROOTS = (Path("../runs"),)


@dataclass(frozen=True)
class WorkbenchSettings:
    eval_root: Path
    graph_root: Path
    frames_root: Path
    extra_graph_roots: tuple[Path, ...] = DEFAULT_EXTRA_GRAPH_ROOTS


settings = WorkbenchSettings(DEFAULT_EVAL_ROOT, DEFAULT_GRAPH_ROOT, DEFAULT_FRAMES_ROOT)
app = FastAPI(title="DirectMe Debug Workbench", version="0.1")


# ---------------------------------------------------------------------------
# Artifact discovery and path safety
# ---------------------------------------------------------------------------
def _safe_relative(root: Path, relative: str) -> Path:
    """Resolve ``relative`` under ``root`` while rejecting traversal."""
    root = root.resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Path is outside the allowed root") from exc
    return candidate


def _is_under(path: Path, root: Path | None) -> bool:
    if root is None:
        return False
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _allowed_graph_path(path: str) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = (REPO_ROOT / candidate).resolve()
    else:
        candidate = candidate.resolve()
    if candidate.suffix.lower() != ".json" or not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Scene graph not found: {path}")
    allowed_roots = (REPO_ROOT, settings.graph_root, settings.frames_root, *settings.extra_graph_roots)
    if not any(_is_under(candidate, root) for root in allowed_roots):
        raise HTTPException(status_code=403, detail="Scene graph is outside the allowed roots")
    return candidate


def _eval_file(relative: str) -> Path:
    path = _safe_relative(settings.eval_root, relative)
    if not path.is_file() or path.suffix.lower() != ".json":
        raise HTTPException(status_code=404, detail=f"Evaluation JSON not found: {relative}")
    return path


@lru_cache(maxsize=64)
def _load_eval(relative: str) -> dict[str, Any]:
    try:
        return json.loads(_eval_file(relative).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Cannot read evaluation JSON: {exc}") from exc


def _eval_summary(relative: str) -> dict[str, Any]:
    data = _load_eval(relative)
    overall = data.get("overall", {})
    details = data.get("details", [])
    wrong = [item for item in details if not item.get("is_correct", True)]
    zero = [item for item in details if item.get("zero_retrieval")]
    return {
        "id": relative,
        "name": Path(relative).name,
        "path": str(_eval_file(relative)),
        "overall": overall,
        "total": len(details),
        "wrong": len(wrong),
        "zero_retrieval": len(zero),
        "config": data.get("config", {}),
    }


def _detail_index(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item.get("qid")): item for item in data.get("details", [])}


def _graph_candidates(detail: dict[str, Any], data: dict[str, Any]) -> list[Path]:
    candidates: list[Path] = []
    graph_json = detail.get("graph_json") or data.get("config", {}).get("graph_json")
    if graph_json:
        candidates.append(Path(str(graph_json)))
    uid = strip_mcq_uid(str(detail.get("video_uid", "")))
    if uid and settings.graph_root:
        found = find_graph_for_uid(str(settings.graph_root), uid)
        if found:
            candidates.append(Path(found))
    candidates.append(REPO_ROOT / "tmp/directme_scal3r_full_pipeline/directme_mapping_run/scene_graph.json")
    return candidates


def _raw_qa_item(detail: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    """The original QA entry, which carries fields the eval summary omits.

    Evaluation ``details`` do not keep ``question_timestamps``; the evidence
    preparation API does. The source QA directory is recorded in the eval
    config, and its files are named ``<video_uid>-mcq.json``.
    """
    qid = str(detail.get("qid", ""))
    wanted = {qid, qid.rsplit("_", 1)[0]} if "_" in qid else {qid}
    qa_dir = Path(str(data.get("config", {}).get("qa_dir", "")))
    uid = strip_mcq_uid(str(detail.get("video_uid", "")))
    source = qa_dir / f"{uid}-mcq.json"
    if source.is_file():
        try:
            entries = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            entries = []
        for entry in entries if isinstance(entries, list) else []:
            if str(entry.get("qid")) in wanted or str(entry.get("q_id")) in wanted:
                return entry
    # Last resort: the eval detail with any timestamp the frontend supplied.
    return dict(detail)


def _resolve_graph(detail: dict[str, Any], data: dict[str, Any]) -> Path:
    for candidate in _graph_candidates(detail, data):
        if candidate.is_file():
            return candidate.resolve()
    raise HTTPException(status_code=404, detail=f"No scene graph found for video {detail.get('video_uid')}")


def _public_frame_path(path: str) -> str:
    """A URL the frontend can use for any frame the workbench is allowed to read."""
    absolute = Path(path)
    if not absolute.is_absolute():
        absolute = (REPO_ROOT / absolute).resolve()
    return "/api/frame?path=" + _quote(str(absolute))


def _quote(value: str) -> str:
    from urllib.parse import quote

    return quote(value, safe="")


def _ensure_workbench_frames(evidence: dict[str, Any], video_uid: Any) -> dict[str, Any]:
    """Give the UI frames even when no CLIP model is loaded.

    ``prepare_question_evidence`` mirrors the evaluator exactly, and its frame
    selection is CLIP-reranked. In the read-only workbench no GPU model is
    loaded, so ``clip_score_paths`` returns no ranked frames. Fall back to the
    retrieved nodes' causal keyframes (and, if there are still none, the frames
    immediately before the question time) so the evidence panel is never empty.
    The evaluator-visible counts stay untouched; the fallback is reported as
    ``selection_mode``.
    """
    if evidence.get("frame_paths"):
        return {**evidence, "selection_mode": "clip_rerank"}
    import re

    picked: list[str] = []
    seen: set[str] = set()
    for item in evidence.get("spatial_items", []):
        for path in item.get("keyframes", []):
            if path and path not in seen:
                picked.append(str(path))
                seen.add(path)
    if len(picked) < 4 and settings.frames_root and video_uid:
        uid = strip_mcq_uid(str(video_uid))
        video_dir = settings.frames_root / uid
        if video_dir.is_dir():
            ts = float(evidence.get("timestamp_s", 0.0))
            index = max(0, int(round(ts)))
            for path in sorted(video_dir.glob("frame_*.png")):
                match = re.search(r"(\d+)", path.stem)
                if match and abs(int(match.group(1)) - index) <= 2:
                    if str(path) not in seen:
                        picked.append(str(path))
                        seen.add(str(path))
    picked = picked[:16]
    out = dict(evidence)
    out["frame_paths"] = picked
    out["frame_timestamps_s"] = [
        float(int(re.search(r"(\d+)", Path(p).stem).group(1)))
        for p in picked
        if re.search(r"(\d+)", Path(p).stem)
    ] or None
    out["selection_mode"] = "graph_keyframes_no_clip"
    return out


def _frame_urls(evidence: dict[str, Any]) -> dict[str, Any]:
    out = dict(evidence)
    out["frame_urls"] = [_public_frame_path(p) for p in evidence.get("frame_paths", [])]
    for item in out.get("spatial_items", []):
        item["keyframe_urls"] = [_public_frame_path(p) for p in item.get("keyframes", [])]
    return out


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------
@app.get("/api/config")
def get_config() -> dict[str, Any]:
    return {
        "eval_root": str(settings.eval_root),
        "graph_root": str(settings.graph_root),
        "frames_root": str(settings.frames_root),
        "repo_root": str(REPO_ROOT),
    }


@app.get("/api/evals")
def list_evals() -> dict[str, Any]:
    files = [
        path
        for path in settings.eval_root.rglob("*.json")
        if path.is_file() and "details" in path.read_text(encoding="utf-8", errors="ignore")[:4096]
    ]
    # Newest first; ties break lexicographically for deterministic listings.
    files.sort(key=lambda path: (path.stat().st_mtime, path.name), reverse=True)
    return {"evals": [_eval_summary(path.relative_to(settings.eval_root).as_posix()) for path in files]}


@app.get("/api/evals/{eval_id:path}")
def get_eval(eval_id: str, wrong_only: bool = False) -> dict[str, Any]:
    data = _load_eval(eval_id)
    summary = _eval_summary(eval_id)
    details = data.get("details", [])
    if wrong_only:
        details = [item for item in details if not item.get("is_correct", True)]
    # Keep the payload bounded; graph_json can be large but is needed to link
    # each question back to its exact scene graph.
    slim = []
    for item in details:
        row = {k: v for k, v in item.items() if k != "spatial_items"}
        slim.append(row)
    return {**summary, "details": slim}


@app.get("/api/question")
def get_question(
    eval_id: str,
    qid: str,
    evidence: bool = Query(True, description="Also recompute retrieval and the VLM prompt"),
    top_k: int = 32,
    reachable_radius: float = 10.0,
    enhanced_retrieval: bool = False,
    clean_prior: bool = True,
) -> dict[str, Any]:
    data = _load_eval(eval_id)
    detail = _detail_index(data).get(qid)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Question {qid} is not in {eval_id}")

    graph_path = _resolve_graph(detail, data)
    result: dict[str, Any] = {
        "detail": {k: v for k, v in detail.items() if k != "spatial_items"},
        "stored_spatial_items": detail.get("spatial_items", []),
        "graph_path": str(graph_path),
    }
    if not evidence:
        return result

    graph = load_graph(str(graph_path), None)
    item = _raw_qa_item(detail, data)
    item.setdefault("video_uid", detail.get("video_uid"))
    item.setdefault("qid", detail.get("qid"))
    item.setdefault("question", detail.get("question"))
    item.setdefault("options", detail.get("options", {}))
    if "question_timestamps" not in item:
        raise HTTPException(
            status_code=404,
            detail=f"Original QA file for {detail.get('video_uid')} is unavailable; cannot resolve the question timestamp",
        )
    try:
        prepared = prepare_question_evidence(
            graph,
            item,
            top_k=top_k,
            reachable_radius_m=reachable_radius,
            frames_root=str(settings.frames_root),
            enhanced_retrieval=enhanced_retrieval,
            clean_prior=clean_prior,
        )
    except Exception as exc:  # Surface evaluator failures verbatim; they are the thing being debugged.
        raise HTTPException(status_code=500, detail=f"Evidence preparation failed: {type(exc).__name__}: {exc}") from exc
    prepared = _ensure_workbench_frames(prepared, detail.get("video_uid"))
    result["evidence"] = _frame_urls(prepared)
    return result


@app.get("/api/graph")
def get_graph(path: str) -> JSONResponse:
    graph_path = _allowed_graph_path(path)
    return JSONResponse(json.loads(graph_path.read_text(encoding="utf-8")))


def _compact_check(check: dict[str, Any]) -> dict[str, Any]:
    """Drop plot point arrays and cap item lists: these are rendered as text."""
    out = {k: v for k, v in check.items() if k != "plot"}
    items = out.get("items")
    if isinstance(items, list):
        out["items"] = [
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in items[:8]
        ]
    return out


@app.get("/api/graph/summary")
def get_graph_summary(path: str) -> dict[str, Any]:
    graph_path = _allowed_graph_path(path)
    from directme.viz.scene_report import run_checks, summarize_graph

    raw = json.loads(graph_path.read_text(encoding="utf-8"))
    try:
        summary = summarize_graph(raw, graph_path=graph_path, frames_root=settings.frames_root)
        checks = run_checks(summary)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Graph diagnostics failed: {type(exc).__name__}: {exc}") from exc
    return {
        "path": str(graph_path),
        "meta": summary.meta,
        "metrics": summary.metrics,
        "counts": {
            "nodes": len(summary.nodes),
            "places": len(summary.places),
            "edges": len(summary.edges),
            "frames": len(summary.frames),
        },
        "checks": [_compact_check(check) for check in checks],
    }


@app.get("/api/topdown")
def get_topdown(path: str, timestamp: float | None = None) -> FileResponse:
    graph_path = _allowed_graph_path(path)
    from directme.mapping.scene_graph import SceneGraph
    from directme.retrieval.pose_lookup import pose_from_graph_timeline
    from directme.viz.topdown import render_topdown_map

    graph = SceneGraph.load_json(graph_path)
    pose = None
    if timestamp is not None:
        pose = pose_from_graph_timeline(graph, timestamp=timestamp)
    import tempfile

    out = Path(tempfile.gettempdir()) / "directme_workbench_topdown.png"
    try:
        fig, _ = render_topdown_map(graph, current_pose=pose)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Top-down rendering failed: {type(exc).__name__}: {exc}") from exc
    finally:
        import matplotlib.pyplot as plt

        plt.close("all")
    media_type = mimetypes.guess_type(out)[0] or "image/png"
    return FileResponse(out, media_type=media_type, headers={"Cache-Control": "no-store"})


@app.get("/api/frame")
def get_frame(path: str) -> FileResponse:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = (REPO_ROOT / candidate).resolve()
    else:
        candidate = candidate.resolve()
    allowed_roots = (REPO_ROOT, settings.frames_root, settings.graph_root)
    if not any(_is_under(candidate, root) for root in allowed_roots):
        raise HTTPException(status_code=403, detail="Frame is outside the allowed roots")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Frame not found: {path}")
    media_type = mimetypes.guess_type(candidate)[0] or "application/octet-stream"
    if not media_type.startswith("image/") or media_type == "image/svg+xml":
        raise HTTPException(status_code=403, detail="Expected a raster image")
    return FileResponse(candidate, media_type=media_type, headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def configure(eval_root: Path, graph_root: Path, frames_root: Path, extra_graph_roots: list[Path] | None = None) -> None:
    global settings
    settings = WorkbenchSettings(
        eval_root,
        graph_root,
        frames_root,
        tuple(extra_graph_roots or DEFAULT_EXTRA_GRAPH_ROOTS),
    )
    _load_eval.cache_clear()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument("--graph-root", type=Path, default=DEFAULT_GRAPH_ROOT)
    parser.add_argument("--frames-root", type=Path, default=DEFAULT_FRAMES_ROOT)
    parser.add_argument(
        "--extra-graph-root",
        type=Path,
        action="append",
        default=[],
        help="additional root that may contain scene graphs recorded by old evaluations (repeatable)",
    )
    args = parser.parse_args()

    configure(
        args.eval_root.resolve(),
        args.graph_root.resolve(),
        args.frames_root.resolve(),
        [path.resolve() for path in args.extra_graph_root] or None,
    )
    web_root = REPO_ROOT / "directme/demo/web"
    app.mount("/", StaticFiles(directory=str(web_root), html=True), name="web")

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
