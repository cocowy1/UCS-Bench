#!/usr/bin/env python3
"""A/B rerun: wrong direction questions under --enhanced_retrieval.

Replays the wrong questions whose gold option mentions a direction word
(behind/left/right/front) from one eval JSON, re-answers them with the same
Qwen3-VL generator with enhanced retrieval on, and reports which flip.

    CUDA_VISIBLE_DEVICES=2 python tools/rerun_direction_subset.py \
        --eval ucsbench_output/align50/exp0_v06_g0.json \
        --out ucsbench_output/align50/rerun_direction_enhanced.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from directme.eval.eval_ucsbench import (  # noqa: E402
    QAItem,
    build_directme,
    find_graph_for_uid,
    load_clip,
    load_graph,
    load_qa,
    qa_to_item,
    run_query,
)


def _to_qa_item(raw: dict) -> QAItem:
    return QAItem(
        video_uid=str(raw.get("video_uid", "")),
        qid=str(raw.get("qid") or raw.get("q_id", "")),
        question=str(raw.get("question", "")),
        options={k: str(v) for k, v in (raw.get("options") or {}).items()},
        answer_label=str(raw.get("answer_label", "")),
        qtype=str(raw.get("qtype", "")),
        category=str(raw.get("category", "")),
        subcategory=str(raw.get("subcategory", "")),
        question_timestamp=float(_ts_sec(raw["question_timestamps"])),
    )


def _ts_sec(ts: str) -> float:
    parts = [float(p) for p in str(ts).strip().split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return float(parts[0])

REPO = Path(__file__).resolve().parent.parent
DIRECTIONS = ("behind", "left", "right", "front")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", default="ucsbench_output/align50/exp0_v06_g0.json")
    parser.add_argument("--graph_root", default="../runs/ucsbench_perception_graphs_geomfix")
    parser.add_argument("--frames_root", default="data/UCS-Bench/data_frames_1fps")
    parser.add_argument("--qa_root", default="./ucsbench_output/align50/qa_dev500_0")
    parser.add_argument("--model_path", default="../Qwen3-VL-8B-Instruct")
    parser.add_argument("--device_map", default="cuda")
    parser.add_argument("--out", default="ucsbench_output/align50/rerun_direction_enhanced.json")
    args = parser.parse_args()

    eval_path = Path(args.eval)
    data = json.loads(eval_path.read_text(encoding="utf-8"))

    # The 27 wrong direction questions, grouped per video so each graph loads once.
    per_video: dict[str, list[dict]] = defaultdict(list)
    for detail in data["details"]:
        if detail.get("is_correct"):
            continue
        gold = str(detail.get("options", {}).get(detail.get("answer_label"), "")).lower()
        direction = next((k for k in DIRECTIONS if re.search(rf"\b{k}", gold)), None)
        if direction:
            per_video[str(detail["video_uid"])].append(detail)
    total = sum(len(v) for v in per_video.values())
    print(f"[subset] {total} wrong direction questions across {len(per_video)} videos")

    clip_model, clip_processor = load_clip(str(REPO / "ckpts/clip-vit-base-patch32"), device="cuda")
    dm = build_directme(mode="qwen", model_path=args.model_path, device_map=args.device_map, graph=None)

    # Baseline lookup for the comparison table.
    baseline = {str(d["qid"]): d for d in data["details"]}

    results = []
    flips = stays = still_wrong = 0
    for video_uid, details in sorted(per_video.items()):
        graph_json = find_graph_for_uid(args.graph_root, video_uid)
        if graph_json is None:
            print(f"[WARN] no graph for {video_uid}")
            continue
        graph = load_graph(graph_json, None)
        dm.graph = graph

        for qa_path in sorted(Path(args.qa_root).glob(f"{video_uid}-mcq.json")):
            qa_items = load_qa(qa_path)
            for detail in details:
                qid = str(detail["qid"])
                match = next((q for q in qa_items if str(q.get("qid")) == qid or str(q.get("q_id")) == qid), None)
                if match is None:
                    print(f"[WARN] raw QA not found for {qid}")
                    continue
                item = qa_to_item(_to_qa_item(match), clip_model, clip_processor, "cuda", clip_top_k=32)
                result = run_query(
                    dm, item,
                    top_k=32, reachable_radius_m=10.0,
                    frames_root=args.frames_root, input_fps=1.0,
                    enhanced_retrieval=True, clean_prior=True,
                )
                base = baseline.get(qid, {})
                now_correct = bool(result.get("is_correct"))
                was_correct = bool(base.get("is_correct"))
                tag = "FLIP" if now_correct and not was_correct else ("SAME-WRONG" if not now_correct else "SAME-RIGHT")
                flips += tag == "FLIP"
                stays += tag == "SAME-RIGHT"
                still_wrong += tag == "SAME-WRONG"
                print(f"[{tag}] {qid}: {base.get('predicted_label')}->{result.get('predicted_label')} "
                      f"(gold {result.get('answer_label')}) zero_ret={result.get('zero_retrieval')}")
                results.append({
                    "qid": qid,
                    "question": result.get("question"),
                    "gold": result.get("answer_label"),
                    "baseline_predicted": base.get("predicted_label"),
                    "enhanced_predicted": result.get("predicted_label"),
                    "baseline_correct": was_correct,
                    "enhanced_correct": now_correct,
                    "flip": tag,
                    "zero_retrieval": result.get("zero_retrieval"),
                    "matched_count": result.get("matched_count"),
                    "num_keyframes": result.get("num_keyframes"),
                })

    summary = {
        "config": {"source_eval": str(eval_path), "enhanced_retrieval": True, "clean_prior": True},
        "total": len(results),
        "flips": flips,
        "same_right": stays,
        "still_wrong": still_wrong,
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] flips={flips} same-right={stays} still-wrong={still_wrong} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
