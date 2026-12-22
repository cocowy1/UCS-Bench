#!/usr/bin/env python3
"""UCS-Bench evaluation with DirectMe + VLM (public reproduction entrypoint).

The evidence half of this script is the internal evaluator's
(``directme.eval.eval_ucsbench``): for every question it calls
``prepare_question_evidence`` for the causal graph retrieval, the spatial-prior
text, frame selection and the multiple-choice prompt. Only generation is
implemented here (local Transformers or an OpenAI-compatible endpoint), so this
script and ``directme/eval/eval_ucsbench.py`` with the same switches show the
VLM the same prompt and the same frames.

Per question:
1. Resolve the ego pose at the question timestamp and retrieve the subgraph
   causally (only observations at/before the question time).
2. Build the spatial-memory prior text from the retrieved nodes.
3. Select frames: recent anchors up to the question time, a uniform temporal
   backbone over the clip so far, and CLIP-reranked graph keyframes, in
   chronological order.
4. Send the prompt and frames to the VLM, parse the option letter and compare
   it with the ground truth.

Inputs
------
Questions, in one of two forms (pass exactly one):

* ``--qa_dir``: the UCS-Bench annotation directory (``MC_QAs_v20``), the input
  the internal evaluator takes;
* ``--questions``: a JSONL file, one object per line::

    {
      "video_uid":       "video_001",        # must match a scene-graph directory
      "query_timestamp": 81.0,               # seconds into the video
      "question":        "Where is the vending machine relative to me?",
      "options":         ["A. On your left", "B. Behind you", ...],
      "answer_idx":      2,                  # 0-based index of the correct option
      "dimension":       "position_orientation"
    }

Scene graphs: ``--graphs-dir`` holds one graph per video, either
``<graphs-dir>/<video_uid>/scene_graph.json`` (the layout of the released
UCS-Bench graphs) or ``<graphs-dir>/<video_uid>.json``. Graphs are loaded one
video at a time.

``--frames-root`` points at the extracted 1-fps frames
(``<frames-root>/<video_uid>/frame_XXXXXX.png``). Graphs built on another
machine store absolute keyframe paths; this root lets the script re-locate them
(see ``directme.datasets.frame_paths``).

Usage
-----
The defaults are the configuration reported for UCS-Bench (128 frames,
enhanced retrieval, clean prior, count-letter debias). Local Transformers::

    python examples/evaluate_ucsbench_vlm.py \\
        --qa_dir /data/UCS-Bench/MC_QAs_v20 \\
        --graphs-dir /data/UCS-Bench/graphs_v2 \\
        --frames-root /data/UCS-Bench/data_frames_1fps \\
        --backend transformers --model Qwen/Qwen3-VL-8B-Instruct \\
        --clip-model ckpts/clip-vit-base-patch32 \\
        --out results/directme_qwen3vl.json

OpenAI-compatible endpoint (for example vLLM serving Qwen3-VL)::

    python examples/evaluate_ucsbench_vlm.py \\
        --questions /data/UCS-Bench/questions.jsonl \\
        --graphs-dir /data/UCS-Bench/graphs_v2 \\
        --frames-root /data/UCS-Bench/data_frames_1fps \\
        --backend openai --model qwen3-vl-8b-instruct \\
        --base-url http://localhost:8000/v1 --api-key EMPTY \\
        --clip-model ckpts/clip-vit-base-patch32 \\
        --out results/directme_qwen3vl.json

The behaviour of the first release (32 CLIP-reranked graph keyframes,
prior-first prompt) is ``--no-enhanced-retrieval --no-clean-prior
--max-keyframes 32``.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import time
import traceback
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any

LETTERS = "ABCDE"


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------

def _strip_option_letter(text: str) -> str:
    return re.sub(r"^[A-E][.)]\s*", "", str(text))


def load_questions_native(qa_dir: str) -> list[dict[str, Any]]:
    """UCS-Bench annotation directory, read exactly like the internal evaluator reads it."""
    from directme.eval.eval_ucsbench import load_qa_items_from_dir

    rows = []
    for qa_items in load_qa_items_from_dir(qa_dir).values():
        for qa in qa_items:
            rows.append({
                "video_uid": qa.video_uid,
                "qid": qa.qid,
                "question": qa.question,
                "options": dict(qa.options),
                "timestamp": qa.question_timestamp,
                "answer_label": qa.answer_label,
                "category": qa.category,
                "subcategory": qa.subcategory,
            })
    return rows


def load_questions_jsonl(path: str) -> list[dict[str, Any]]:
    """JSONL questions (see the module docstring) in the internal item format."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            options_raw = q.get("options", [])
            if isinstance(options_raw, dict):
                options = {str(k).strip().upper()[:1]: str(v) for k, v in options_raw.items()}
            else:
                options = {LETTERS[i]: _strip_option_letter(o) for i, o in enumerate(options_raw)}
            if not options:
                raise ValueError(f"{path}:{line_no}: a question needs options")
            if len(options) > len(LETTERS):
                raise ValueError(f"{path}:{line_no}: at most {len(LETTERS)} options are supported")
            gt_idx = q.get("answer_idx", q.get("correct_idx"))
            answer_label = str(q.get("answer_label") or "").strip().upper()
            if not answer_label and gt_idx is not None:
                answer_label = LETTERS[int(gt_idx)]
            rows.append({
                "video_uid": str(q["video_uid"]),
                "qid": str(q.get("qid", "")),
                "question": q["question"],
                "options": options,
                "timestamp": float(q.get("query_timestamp", q.get("timestamp", 0.0))),
                "answer_label": answer_label,
                "category": str(q.get("dimension") or "unknown"),
                "subcategory": str(q.get("subcategory") or ""),
            })
    return rows


def group_by_video(rows: list[dict[str, Any]]) -> "OrderedDict[str, list[dict[str, Any]]]":
    """Questions per video, in order of first appearance; by question time within a video.

    The internal evaluator answers a video's questions in question-time order
    with one CLIP feature cache per video; doing the same keeps the two runs
    comparable frame for frame.
    """
    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for r in rows:
        groups.setdefault(r["video_uid"], []).append(r)
    for video_rows in groups.values():
        video_rows.sort(key=lambda r: r["timestamp"])
    return groups


def question_key(r: dict[str, Any]) -> tuple:
    """Identifies a question in the input rows (``timestamp``) and in saved predictions (``query_timestamp``)."""
    ts = r["timestamp"] if "timestamp" in r else r["query_timestamp"]
    return (r["video_uid"], r.get("qid") or r["question"], round(float(ts), 3))


# ---------------------------------------------------------------------------
# VLM
# ---------------------------------------------------------------------------

def _png_data_url(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class VLMBackend:
    """Answers one prompt with a list of frames; the frames come before the text."""

    def __init__(self, backend: str, model: str, base_url: str | None, api_key: str | None,
                 max_new_tokens: int, max_image_size: int, device_map: str = "cuda") -> None:
        self.backend = backend
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.max_image_size = max_image_size
        self._generator = None
        self._client = None
        if backend == "transformers":
            # The generator of the internal evaluator: same loading, same image
            # resizing (longest side <= max_image_size), same greedy decoding.
            from directme.pipeline import QwenVLGenerator

            print(f"[vlm] Loading {model} ...")
            self._generator = QwenVLGenerator(
                model_path=model, device_map=device_map,
                max_new_tokens=max_new_tokens, max_image_size=max_image_size,
            )
        elif backend == "openai":
            from openai import OpenAI

            self._client = OpenAI(api_key=api_key or "EMPTY", base_url=base_url)
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def answer(self, prompt: str, images: list, return_letter_scores: bool = False):
        """Answer one prompt; frames come before the text.

        With ``return_letter_scores`` (local Transformers backend only) also
        return the first generation step's logits for the option letters A..E,
        used for count-letter debiasing; the dict is None when the tokenizer
        cannot address every letter as a single token.
        """
        if self._generator is not None:
            if return_letter_scores:
                text, scores = self._generator.answer_multimodal(
                    "", prompt, images, return_letter_scores=True)
                return text, scores
            return self._generator.answer_multimodal("", prompt, images)

        from directme.pipeline import QwenVLGenerator

        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": _png_data_url(QwenVLGenerator._resize(img, self.max_image_size))}}
            for img in images
        ]
        content.append({"type": "text", "text": prompt})
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            temperature=0.0,
            max_tokens=self.max_new_tokens,
        )
        return resp.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _load_frames(paths: list[str]) -> list:
    from PIL import Image

    images = []
    for p in paths:
        try:
            images.append(Image.open(p).convert("RGB"))
        except Exception:
            continue
    return images


def _summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in results if r.get("correct") is not None]
    n_correct = sum(1 for r in scored if r["correct"])
    groups: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in scored:
        g = groups[r.get("category") or "unknown"]
        g["total"] += 1
        g["correct"] += int(bool(r["correct"]))
    return {
        "n_scored": len(scored),
        "n_correct": n_correct,
        "overall_accuracy": (n_correct / len(scored)) if scored else 0.0,
        "n_zero_retrieval": sum(1 for r in results if r.get("zero_retrieval")),
        "n_zero_keyframe": sum(1 for r in results if not r.get("num_keyframes")),
        "per_category": {
            name: {"total": s["total"], "correct": s["correct"],
                   "accuracy": (s["correct"] / s["total"]) if s["total"] else None}
            for name, s in sorted(groups.items())
        },
    }


def _apply_count_letter_debias(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Apply ``directme.eval.count_debias`` to this script's rows (key adaptation).

    The helper speaks the internal evaluator's ``is_correct``; this script's
    rows carry ``correct``. Corrected labels land in ``predicted_label`` /
    ``correct``, the pre-correction values are kept as ``*_nodebias``.
    """
    from directme.eval.count_debias import apply_count_letter_debias

    for r in results:
        r["is_correct"] = r.get("correct")
    meta = apply_count_letter_debias(results)
    for r in results:
        if "is_correct" in r:
            r["correct"] = r.pop("is_correct")
        if "is_correct_nodebias" in r:
            r["correct_nodebias"] = r.pop("is_correct_nodebias")
    return meta


def build_report(args: argparse.Namespace, results: list[dict[str, Any]], extra: dict[str, Any]) -> dict[str, Any]:
    summary = _summarise(results)
    return {
        "model": args.model,
        "backend": args.backend,
        **summary,
        **extra,
        "config": {
            "questions": args.qa_dir or args.questions,
            "graphs_dir": args.graphs_dir,
            **({"causal_snapshots": True} if getattr(args, "causal_snapshots", False) else {}),
            "frames_root": args.frames_root or None,
            "max_image_size": args.max_image_size,
            "max_new_tokens": args.max_new_tokens,
            "top_k": args.top_k,
            "reachable_radius_m": args.reachable_radius_m,
            "enhanced_retrieval": not args.no_enhanced_retrieval,
            "clean_prior": not args.no_clean_prior,
            "clip_label_queries": args.clip_label_queries,
            "max_keyframes": args.max_keyframes,
            "temporal_backbone_ratio": args.temporal_backbone_ratio,
            "semantic_label_sim": args.semantic_label_sim,
            "min_keyframes": args.min_keyframes,
            "strict_causal": not args.no_strict_causal,
            "soft_scoring": not args.no_soft_scoring,
            "frame_fallback": not args.no_frame_fallback,
            "count_letter_debias": args.count_letter_debias,
            "count_logit_center": args.count_logit_center,
            **({"synthetic_count_offsets": list(args.frozen_count.bias)}
               if getattr(args, "frozen_count", None) is not None else {}),
            "count_retrieval_bypass": args.count_retrieval_bypass,
            "prompt_temporal_history": args.prompt_temporal_history,
            "count_extrapolate": args.count_extrapolate,
            "prompt_object_relations": args.prompt_object_relations,
            "prompt_discovery_order": args.prompt_discovery_order,
            "prompt_node_ids": args.prompt_node_ids,
            "event_time_anchor": args.event_time_anchor,
            "time_view_prior": args.time_view_prior,
            "clip_rerank": not args.no_clip_rerank,
            "clip_model": None if args.no_clip_rerank else args.clip_model,
            "input_fps": args.input_fps,
            "language": args.language,
        },
        "predictions": results,
    }


def _matches_settings(saved, settings):
    """Treat absent legacy switches as disabled, never discard enabled switches."""
    def normalized(report):
        config = report["config"].copy()
        for name in ("event_time_anchor", "count_retrieval_bypass", "time_view_prior"):
            if config.get(name) is False:
                del config[name]
        return report["model"], report["backend"], config

    return normalized(saved) == normalized(settings)


def _restore_raw_answers(rows):
    """Resume from model answers so even a completed run retains its raw summary."""
    for row in rows:
        if "predicted_label_nodebias" in row:
            row["predicted_label"] = row.pop("predicted_label_nodebias")
            row["correct"] = row.pop("correct_nodebias")


def _merge_centered(args, questions):
    """Validate all raw shards against the requested inputs before global calibration."""
    from directme.eval.count_center import apply_count_center
    from directme.eval.count_debias import five_number_options
    from directme.retrieval.query_parser import parse_query

    expected = {r["qid"]: r for r in questions}
    if len(expected) != len(questions) or not all(expected):
        raise ValueError("Expected unique nonempty question IDs")
    settings = build_report(args, [], {})
    merged = {}
    for file in args.merge_shards:
        if file.resolve() == Path(args.out).resolve():
            raise ValueError("Use a separate output file for the merged run")
        shard = json.loads(file.read_text(encoding="utf-8"))
        batch = shard["predictions"]
        if not shard["complete"] or len(batch) != shard["n_questions"]:
            raise ValueError(f"Incomplete shard: {file}")
        if not _matches_settings(shard, settings):
            raise ValueError(f"Configuration mismatch: {file}")
        for row in batch:
            qid = row["qid"]
            if qid not in expected or qid in merged:
                raise ValueError(f"Unknown or duplicate qid: {qid}")
            src = expected[qid]
            if question_key(row) != question_key(src) or any(
                row[k] != src[k] for k in ("question", "options", "answer_label")
            ):
                raise ValueError(f"Question mismatch: {qid}")
            eligible = (five_number_options(src["options"]) is not None
                        and parse_query(src["question"]).wants_count)
            if eligible != (row.get("letter_logits") is not None):
                raise ValueError(f"Unexpected count score coverage: {qid}")
            if row["predicted_label"] not in row["options"] or "predicted_label_nodebias" in row:
                raise ValueError(f"Expected an uncalibrated model answer: {qid}")
            if not 0 < row["num_keyframes"] <= args.max_keyframes:
                raise ValueError(f"Invalid frame count: {qid}")
            merged[qid] = row
    if len(merged) != len(expected):
        raise ValueError(f"Missing {len(expected) - len(merged)} questions")
    results = [merged[q] for q in expected]
    raw = _summarise(results)
    meta = apply_count_center(results, correct_key="correct")
    _save(args, results, {"n_questions": len(results), "complete": True,
                          "raw_summary": raw, "count_letter_debias": meta,
                          "shards": [str(p) for p in args.merge_shards]})
    print(f"[center] {raw['n_correct']} -> {_summarise(results)['n_correct']} / {len(results)}")
    return 0


def run(args: argparse.Namespace) -> int:
    from directme.eval.eval_ucsbench import (
        find_graph_for_uid,
        load_clip,
        load_graph,
        parse_option_from_answer,
        prepare_question_evidence,
    )

    from directme.mapping.causal_snapshots import read_prefix, snapshot_path
    if args.causal_snapshots and (args.input_fps != 1 or args.no_strict_causal or args.allow_missing_graphs
                                  or args.no_enhanced_retrieval or args.no_frame_fallback or not args.frames_root):
        raise SystemExit("Snapshots require complete 1 Hz inputs, strict causal enhanced retrieval and RGB fallback")
    # 1. Questions and graphs. Both are checked before anything is put on a GPU.
    if args.qa_dir and args.questions:
        raise SystemExit("pass either --qa_dir or --questions, not both")
    args.frozen_count = None
    if args.synthetic_count_probes:
        from directme.eval.stream_count import FrozenCount, prefix_graph

        if (args.backend != "transformers" or args.count_logit_center or args.merge_shards
                or args.no_strict_causal or args.no_enhanced_retrieval or args.no_clean_prior
                or args.no_frame_fallback or not args.frames_root or args.input_fps != 1):
            raise SystemExit("Synthetic calibration requires local Transformers, strict causal "
                             "1 fps frames, enhanced retrieval and clean prior, without batch fitting")
        probes = json.loads(args.synthetic_count_probes.read_text(encoding="utf-8"))
        args.frozen_count = FrozenCount.from_probes(probes["text"], probes["gray"], probes["seed"])
        args.count_letter_debias = False
    checked = args.frozen_count is not None or args.count_logit_center
    if args.count_logit_center and (not args.count_letter_debias or args.backend != "transformers"):
        raise SystemExit("--count-logit-center needs local Transformers and count letter logits")
    if args.merge_shards and (not args.count_logit_center or args.shard or args.limit or args.resume):
        raise SystemExit("--merge-shards requires --count-logit-center without --shard/--limit/--resume")
    if args.count_letter_debias and args.backend != "transformers":
        # An OpenAI-compatible endpoint does not expose option logits, so the
        # correction has nothing to read; disable it instead of failing.
        print("[debias] --count-letter-debias needs the local generator's first-step option "
              "logits; --backend openai does not expose them — the correction is disabled for "
              "this run (reproduce_ucsbench.sh passes --no-count-letter-debias automatically)")
        args.count_letter_debias = False
    from directme.eval.count_debias import five_number_options
    from directme.retrieval.query_parser import parse_query

    def wants_count(row: dict[str, Any]) -> bool:
        # Same gate as the internal evaluator's run_query: number-word counting
        # questions, as recognised by the query parser AND by the option texts.
        return bool(parse_query(row["question"]).wants_count)

    rows = load_questions_native(args.qa_dir) if args.qa_dir else load_questions_jsonl(args.questions)
    if args.merge_shards:
        return _merge_centered(args, rows)
    groups = group_by_video(rows)
    if args.shard:
        index, count = (int(x) for x in args.shard.split("/"))
        picked = sorted(groups)[index::count]
        groups = OrderedDict((vid, groups[vid]) for vid in picked)
    n_questions = sum(len(v) for v in groups.values())
    print(f"[data] {n_questions} questions on {len(groups)} videos")

    graph_paths = {vid: find_graph_for_uid(args.graphs_dir, vid) for vid in groups}
    missing = sorted(vid for vid, p in graph_paths.items() if p is None)
    if missing:
        shown = ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else "")
        print(f"[error] no scene graph for {len(missing)} of {len(groups)} videos: {shown}", file=sys.stderr)
        if not args.allow_missing_graphs:
            raise SystemExit("build the missing graphs (see the README) or pass --allow-missing-graphs "
                             "to evaluate the rest only")
    if args.causal_snapshots:
        for vid, group in groups.items():
            for row in group:
                path = snapshot_path(graph_paths[vid], row["timestamp"])
                if not path.is_file():
                    raise FileNotFoundError(path)
    if args.frames_root:
        absent = sorted(vid for vid in groups if not (Path(args.frames_root) / vid).is_dir())
        if absent:
            shown = ", ".join(absent[:20]) + (" ..." if len(absent) > 20 else "")
            print(f"[warn] no frames directory for {len(absent)} videos under {args.frames_root}: {shown}")

    # 2. What is already done (only with --resume).
    results: list[dict[str, Any]] = []
    done: set[tuple] = set()
    if args.resume and Path(args.out).is_file():
        checkpoint = json.loads(Path(args.out).read_text(encoding="utf-8"))
        if args.time_view_prior or checkpoint.get("config", {}).get("time_view_prior") or checked or args.causal_snapshots or checkpoint.get("config", {}).get("causal_snapshots") or "synthetic_count_offsets" in checkpoint.get("config", {}):
            settings = build_report(args, [], {})
            if not _matches_settings(checkpoint, settings):
                raise ValueError("Resume configuration mismatch")
        previous = checkpoint.get("predictions", [])
        if checked:
            expected = {question_key(r) for group in groups.values() for r in group}
            keys = {question_key(r) for r in previous}
            if len(keys) != len(previous) or not keys <= expected:
                raise ValueError("Resume shard mismatch or duplicate questions")
            if args.count_logit_center:
                _restore_raw_answers(previous)
        results = list(previous)
        done = {question_key(r) for r in previous}
        print(f"[resume] {len(done)} answered questions found in {args.out}")

    # 3. Models.
    clip_model = clip_processor = None
    clip_device = "cuda"
    if not args.no_clip_rerank:
        try:
            import torch

            clip_device = "cuda" if torch.cuda.is_available() else "cpu"
            clip_model, clip_processor = load_clip(args.clip_model, device=clip_device)
            print(f"[clip] loaded {args.clip_model} on {clip_device}")
        except Exception as exc:
            # Frame selection is CLIP reranking; without it the VLM sees other
            # frames and the accuracy is not comparable to the reported runs.
            raise SystemExit(f"[error] CLIP could not be loaded from {args.clip_model} ({exc}); "
                             "point --clip-model at a CLIP checkpoint") from exc
    vlm = VLMBackend(args.backend, args.model, args.base_url, args.api_key,
                     args.max_new_tokens, args.max_image_size, args.device_map)
    print("[config] " + json.dumps(build_report(args, [], {})["config"]))

    # 4. Evaluate, one graph in memory at a time.
    errors = 0
    answered = 0
    t_start = time.time()
    stop = False
    for vid, video_rows in groups.items():
        if graph_paths[vid] is None or stop:
            continue
        todo = [r for r in video_rows if question_key(r) not in done]
        if not todo:
            continue
        graph = None if args.causal_snapshots else load_graph(graph_paths[vid], None)
        image_feat_cache: dict = {}
        label_feat_cache: dict = {}
        for r in todo:
            answered += 1
            if args.causal_snapshots:
                graph = read_prefix(graph_paths[vid], vid, r["timestamp"])
            try:
                evidence = prepare_question_evidence(
                    prefix_graph(graph, r["timestamp"]) if args.frozen_count else graph,
                    {"question": r["question"], "options": r["options"],
                     "question_timestamps": r["timestamp"], "video_uid": vid},
                    language=args.language,
                    top_k=args.top_k,
                    reachable_radius_m=args.reachable_radius_m,
                    frames_root=None if args.no_frame_fallback else (args.frames_root or None),
                    input_fps=args.input_fps,
                    min_keyframes=args.min_keyframes,
                    strict_causal=not args.no_strict_causal,
                    soft_scoring=not args.no_soft_scoring,
                    enhanced_retrieval=not args.no_enhanced_retrieval,
                    temporal_backbone_ratio=args.temporal_backbone_ratio,
                    semantic_label_sim=args.semantic_label_sim,
                    clean_prior=not args.no_clean_prior,
                    clip_label_queries=args.clip_label_queries,
                    max_keyframes=args.max_keyframes,
                    clip_model=clip_model, clip_processor=clip_processor, clip_device=clip_device,
                    image_feat_cache=image_feat_cache, label_feat_cache=label_feat_cache,
                    temporal_history=args.prompt_temporal_history,
                    count_extrapolate=args.count_extrapolate,
                    object_relations=args.prompt_object_relations,
                    discovery_order=args.prompt_discovery_order,
                    node_ids=args.prompt_node_ids,
                    event_time_anchor=args.event_time_anchor,
                    time_view_prior=args.time_view_prior,
                    count_retrieval_bypass=args.count_retrieval_bypass,
                )
                images = _load_frames(evidence["frame_paths"])
                if checked or args.causal_snapshots:
                    times = evidence.get("frame_timestamps_s")
                    if not images or len(images) != len(evidence["frame_paths"]):
                        raise ValueError("Missing or unreadable visual evidence")
                    if (args.frozen_count or args.causal_snapshots) and (not times or len(times) != len(images)
                                              or times != sorted(set(times)) or times[0] < 0):
                        raise ValueError("Invalid evidence timestamps")
                    if times and not args.no_strict_causal and max(times) > r["timestamp"] + 1e-6:
                        raise ValueError("Post-question frame in strict causal evaluation")
                # Letter logits are captured only on number-word counting
                # questions — the same intent+options gate as the internal
                # evaluator's run_query (the correction itself runs once the
                # whole run exists to fit the five letter utilities).
                letter_logits = None
                if ((checked or args.count_letter_debias) and wants_count(r)
                        and five_number_options(r["options"]) is not None):
                    raw_answer, letter_logits = vlm.answer(
                        evidence["prompt"], images, return_letter_scores=True)
                    if checked and not letter_logits:
                        raise ValueError("Missing first-step count logits")
                else:
                    raw_answer = vlm.answer(evidence["prompt"], images)
            except Exception as exc:
                if args.causal_snapshots:
                    raise
                errors += 1
                print(f"[error] {vid} qid={r.get('qid')} {r['question']!r}: {exc}", file=sys.stderr)
                traceback.print_exc()
                continue

            predicted = parse_option_from_answer(raw_answer)
            if checked and predicted not in r["options"]:
                errors += 1
                print(f"[error] invalid prediction for {r['qid']}", file=sys.stderr)
                continue
            raw_letter = predicted
            if args.frozen_count:
                predicted = args.frozen_count.predict(r["question"], r["options"], raw_letter, letter_logits)
            gt = r.get("answer_label") or ""
            correct = (predicted == gt) if gt else None
            results.append({
                "video_uid": vid,
                "qid": r.get("qid"),
                "query_timestamp": r["timestamp"],
                "question": r["question"],
                "category": r.get("category"),
                "subcategory": r.get("subcategory"),
                "options": r["options"],
                "answer_label": gt,
                "predicted_label": predicted,
                "raw_answer": raw_answer,
                "correct": correct,
                "num_keyframes": len(images),
                **({"frame_timestamps_s": times} if checked or args.causal_snapshots else {}),
                **({"predicted_label_nodebias": raw_letter,
                    "correct_nodebias": (raw_letter == gt) if gt else None} if args.frozen_count else {}),
                "num_graph_keyframes": evidence["num_graph_keyframes"],
                "num_fallback_keyframes": evidence["num_fallback_keyframes"],
                "matched_count": evidence["matched_count"],
                "reachable_count": evidence["reachable_count"],
                "zero_retrieval": evidence["zero_retrieval"],
                "count_bypass": evidence.get("count_bypass", False),
                "letter_logits": letter_logits,
            })
            if args.limit and answered >= args.limit:
                stop = True
            if answered % args.save_every == 0 or stop:
                _save(args, results, {"n_questions": n_questions, "complete": False})
            if stop:
                break
            if args.quiet:
                continue
            summary = _summarise(results)
            print(f"  [{answered}] {vid} qid={r.get('qid')} pred={predicted or '-'} gt={gt or '-'} "
                  f"correct={correct} running-acc={summary['overall_accuracy'] * 100:.2f}% "
                  f"frames={len(images)} ({time.time() - t_start:.0f}s)")
        if stop:
            break

    # 5. Letter-position debias for counting questions — the same mechanism as
    # the internal evaluator's --count_letter_debias: fitted on this run's own
    # predicted letters (answer keys never enter the fit) and applied once the
    # whole run is available, so the summary below reflects corrected labels.
    debias_meta = None
    extra = {}
    if args.frozen_count:
        extra["raw_summary"] = _summarise([dict(r, correct=r["correct_nodebias"]) for r in results])
        extra["synthetic_count"] = {"n_scored": sum(r["letter_logits"] is not None for r in results),
                                    "n_changed": sum(r["predicted_label_nodebias"] != r["predicted_label"]
                                                     for r in results)}
    elif args.count_logit_center:
        from directme.eval.count_center import apply_count_center

        extra["raw_summary"] = _summarise(results)
        if args.shard or errors or len(results) != n_questions:
            debias_meta = {"method": "leave_one_video_out", "applied": False,
                           "reason": "pending complete run or --merge-shards"}
            print("[center] raw predictions only. Merge all complete shards before reporting.")
        else:
            debias_meta = apply_count_center(results, correct_key="correct")
    elif args.count_letter_debias:
        debias_meta = _apply_count_letter_debias(results)
        if debias_meta.get("applied"):
            beta = {k: round(v, 3) for k, v in debias_meta["beta"].items()}
            print(f"[debias] letter utilities {beta} on {debias_meta['n_scored']} "
                  f"count answers; {debias_meta['n_changed']} answers changed")
        else:
            print(f"[debias] not applied: {debias_meta.get('reason')}")

    # 6. Report. Complete when every question that has a graph was answered.
    n_with_graph = sum(len(v) for k, v in groups.items() if graph_paths[k] is not None)
    complete = len(results) >= n_with_graph and errors == 0 and not missing
    _save(args, results, {"n_questions": n_questions, "complete": complete,
                          "count_letter_debias": debias_meta, **extra})
    summary = _summarise(results)
    print(f"\n{'=' * 60}\nDirectMe + {args.model} on UCS-Bench\n{'=' * 60}")
    print(f"Questions:        {n_questions}")
    print(f"Answered:         {len(results)}")
    print(f"Errors:           {errors}")
    print(f"Correct:          {summary['n_correct']}")
    print(f"Overall accuracy: {summary['overall_accuracy'] * 100:.2f}%")
    print(f"Zero-retrieval:   {summary['n_zero_retrieval']} "
          f"({summary['n_zero_retrieval'] / max(len(results), 1) * 100:.1f}%)")
    print(f"Zero-keyframe:    {summary['n_zero_keyframe']} "
          f"({summary['n_zero_keyframe'] / max(len(results), 1) * 100:.1f}%)")
    print(f"Time:             {time.time() - t_start:.0f}s")
    print("\nPer-category accuracy:")
    for name, s in summary["per_category"].items():
        print(f"  {name:<60} {s['correct']:>5}/{s['total']:<5} = {s['accuracy'] * 100:.2f}%")
    if errors or missing:
        print("\n[warn] the run is incomplete: "
              + (f"{errors} question(s) raised an error; " if errors else "")
              + (f"{len(missing)} video(s) without a scene graph" if missing else ""),
              file=sys.stderr)
        return 1
    return 0


def _save(args: argparse.Namespace, results: list[dict[str, Any]], extra: dict[str, Any]) -> None:
    if not args.out:
        return
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(build_report(args, results, extra), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="UCS-Bench evaluation with DirectMe + VLM",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    inp = p.add_argument_group("inputs")
    inp.add_argument("--qa_dir", default=None,
                     help="UCS-Bench annotation directory (MC_QAs_v20), as used by the internal evaluator")
    inp.add_argument("--questions", default=None, help="UCS-Bench questions as JSONL")
    inp.add_argument("--graphs-dir", required=True,
                     help="scene graphs, one per video: <dir>/<video_uid>/scene_graph.json or <dir>/<video_uid>.json")
    inp.add_argument("--frames-root", default="",
                     help="root of the extracted 1-fps frames (<root>/<uid>/frame_XXXXXX.png); "
                          "used to re-locate keyframe paths and to select frames")
    inp.add_argument("--causal-snapshots", action="store_true",
                     help="Require a graph snapshot saved before processing any post-question frame")
    inp.add_argument("--input-fps", type=float, default=1.0, help="fps of the extracted frames")
    inp.add_argument("--language", default="en", choices=["en", "zh"])
    inp.add_argument("--out", default="results/ucsbench_eval.json", help="output JSON report")
    inp.add_argument("--allow-missing-graphs", action="store_true",
                     help="evaluate the videos that have a scene graph instead of stopping")

    ev = p.add_argument_group("evaluation")
    ev.add_argument("--synthetic-count-probes", type=Path, metavar="FILE",
                    help="freeze the text and gray probes from tools.make_count_probes before "
                         "loading questions. Calibrate one answer at a time, without batch fitting.")
    ev.add_argument("--count-logit-center", action="store_true",
                    help="replace legacy calibration with leave-one-video-out mean logit subtraction. "
                         "Shards store raw answers until --merge-shards runs.")
    ev.add_argument("--merge-shards", nargs="+", type=Path, metavar="FILE",
                    help="merge complete raw --count-logit-center shards and calibrate once, without inference")
    ev.add_argument("--shard", default="", metavar="I/N",
                    help="evaluate videos I, I+N, ... of the sorted video list (one shard per GPU)")
    ev.add_argument("--resume", action="store_true",
                    help="skip the questions already answered in --out and append to them")
    ev.add_argument("--limit", type=int, default=0, help="stop after this many questions (smoke test)")
    ev.add_argument("--save-every", type=int, default=25, help="rewrite --out after this many questions")
    ev.add_argument("--quiet", action="store_true", help="no per-question progress line")

    rt = p.add_argument_group("retrieval and frames (defaults: the reported configuration)")
    rt.add_argument("--top-k", type=int, default=32, help="number of retrieved graph nodes")
    rt.add_argument("--reachable-radius-m", type=float, default=10.0, help="reachability radius in metres")
    rt.add_argument("--no-enhanced-retrieval", action="store_true",
                    help="v0.6 retrieval: no vocabulary/option matching and no CLIP label fallback")
    rt.add_argument("--no-clean-prior", action="store_true",
                    help="v0.7 prior text and prior-first prompt instead of the visual-first one")
    rt.add_argument("--clip-label-queries", action="store_true",
                    help="score frames against the question plus one short 'a photo of <label>' query per "
                         "parsed/option-matched label (best query wins) instead of one concatenated "
                         "question+options string, 48.3%% of which exceeds CLIP's 77-token limit. "
                         "Measured (Qwen3-VL-8B, 512 px, debias on): sample64 +0.55 pp, held-out 100 "
                         "videos +0.46 pp, pooled 2,444 questions +0.49 pp (+40/-28, p=0.18). Off by "
                         "default; not part of the reported 49.21%% configuration.")
    rt.add_argument("--max-keyframes", type=int, default=128,
                    help="frames shown to the VLM per question (32 under --no-enhanced-retrieval)")
    rt.add_argument("--temporal-backbone-ratio", type=float, default=0.65,
                    help="fraction of --max-keyframes reserved for the uniform temporal backbone")
    rt.add_argument("--semantic-label-sim", type=float, default=0.85,
                    help="minimum CLIP text-to-label cosine similarity for the semantic label fallback "
                         "(<= 0 disables it)")
    rt.add_argument("--min-keyframes", type=int, default=8,
                    help="v0.6 only: fill up with original frames when fewer graph keyframes survive")
    rt.add_argument("--no-strict-causal", action="store_true",
                    help="legacy mode: only node existence is filtered by the question timestamp")
    rt.add_argument("--no-soft-scoring", action="store_true",
                    help="legacy mode: label/color mismatches hard-zero a node's score")
    rt.add_argument("--count-letter-debias", dest="count_letter_debias",
                    action="store_true", default=True,
                    help="correct the VLM's letter-position bias on five-option number-word "
                         "counting questions via the first-step option logits (on by default; "
                         "the same mechanism as the internal evaluator's --count_letter_debias). "
                         "The five letter utilities are fitted on this run's own predicted "
                         "letters — answer keys never enter the fit — and only number-word "
                         "counting questions, whose answer keys are position-uniform by "
                         "construction, are touched. Measured on UCS-Bench v20 (Qwen3-VL-8B): "
                         "COUNT 36.66%% -> 40.87%%, benchmark 48.02%% -> 49.21%%. Zero extra "
                         "forward passes; needs --backend transformers.")
    rt.add_argument("--no-count-letter-debias", dest="count_letter_debias",
                    action="store_false",
                    help="disable the count-letter debias correction")
    rt.add_argument("--count-retrieval-bypass", dest="count_retrieval_bypass",
                    action="store_true",
                    help="experimental: counting questions (the parser's wants_count gate) skip the "
                         "object retrieval and are answered from the chronological frames — recent "
                         "anchors + temporal backbone + CLIP-reranked fill, no graph keyframes and no "
                         "appearance windows; the prior keeps the ego trajectory summary. Measured on "
                         "UCS-Bench v20 (Qwen3-VL-8B, the 2245 counting questions, debias refitted over "
                         "the whole run on both sides): COUNT 40.85%% -> 40.45%% (-0.40pp, 74/65, "
                         "McNemar p=0.50), benchmark 49.26%% -> 49.15%%; before any debias 36.26%% -> "
                         "35.68%% (-0.58pp, p=0.27). The graph keyframes are what helps: without them "
                         "the 1162 questions that were shown them lose 1.46pp, the Object Category Recall "
                         "counting questions 5.16pp (p=0.008). Zero-retrieval counting questions scoring "
                         "above matched ones is a property of those questions, not a gain this switch "
                         "unlocks. Off by default; not part of the reported configuration.")
    rt.add_argument("--prompt-temporal-history", dest="prompt_temporal_history",
                    action="store_true",
                    help="experimental (P0): for past-moment questions, append the matched objects' "
                         "bearings at their observation times to the prior (answer anchored at the event "
                         "time instead of t_q). Off by default; not part of the reported configuration.")
    rt.add_argument("--count-extrapolate", dest="count_extrapolate",
                    action="store_true",
                    help="experimental (P1): on counting questions, state the frame set's time coverage "
                         "and allow rhythm-based extrapolation (directly countable = lower bound). Off by "
                         "default; not part of the reported configuration.")
    rt.add_argument("--prompt-object-relations", dest="prompt_object_relations",
                    action="store_true",
                    help="experimental (P4): on relative-position / distance-comparison questions, add "
                         "pairwise distances between the matched objects from the graph's co-observation "
                         "edges. Off by default.")
    rt.add_argument("--prompt-discovery-order", dest="prompt_discovery_order",
                    action="store_true",
                    help="experimental (P5): on ordering questions, add when each matched class was "
                         "first seen. Off by default.")
    rt.add_argument("--prompt-node-ids", dest="prompt_node_ids",
                    action="store_true",
                    help="experimental (P6): list prior items in first-seen order with their entity "
                         "node ids (ids increase with first detection time), making discovery order "
                         "readable to any ordering question. Off by default.")
    rt.add_argument("--time-view-prior", action=argparse.BooleanOptionalAction, default=False,
                    help="Include elapsed time and reference-view instructions for spatial questions.")
    rt.add_argument("--event-time-anchor", dest="event_time_anchor",
                    action="store_true",
                    help="experimental (P7): on past-event questions whose moment the graph can pin "
                         "down (a visited place, or an object's own observations), render the prior's "
                         "bearings/distances from the observation nearest that moment instead of the "
                         "question-time projection. Off by default.")
    rt.add_argument("--no-frame-fallback", action="store_true",
                    help="disable the original-frame fallback (v0.6) and frame filling (v0.7)")
    rt.add_argument("--clip-model", default="ckpts/clip-vit-base-patch32",
                    help="local CLIP checkpoint for keyframe reranking")
    rt.add_argument("--no-clip-rerank", action="store_true",
                    help="do not use CLIP (not comparable to the reported runs)")

    vlm = p.add_argument_group("VLM")
    vlm.add_argument("--backend", required=True, choices=["openai", "transformers"], help="VLM backend")
    vlm.add_argument("--model", default="qwen3-vl-8b-instruct",
                     help="model served at --base-url, or a local Qwen3-VL checkpoint with --backend transformers")
    vlm.add_argument("--base-url", default=None)
    vlm.add_argument("--api-key", default=None)
    vlm.add_argument("--device-map", default="cuda", help="device_map for --backend transformers")
    vlm.add_argument("--max-new-tokens", type=int, default=32)
    vlm.add_argument("--max-image-size", type=int, default=512,
                     help="frames are resized so that the longest side is at most this many pixels")

    return p


def main() -> None:
    args = build_parser().parse_args()
    sys.exit(run(args))


if __name__ == "__main__":
    main()
