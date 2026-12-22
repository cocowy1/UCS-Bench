"""Paired UCS-Bench v20 evaluation with one retrieval and frame selection per question.

Run from the checkout with PYTHONPATH=. Use one worker per visible GPU, a
different --rank per worker and the same --workers and --output for all.
Run --summarize only after all ranks finish. Never fit a correction per rank.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from directme.eval.count_debias import five_number_options
from directme.eval.eval_ucsbench import (
    find_graph_for_uid, load_clip, load_graph, parse_option_from_answer,
    prepare_question_evidence,
)
from examples.evaluate_ucsbench_vlm import (
    VLMBackend, _apply_count_letter_debias, _load_frames, group_by_video,
    load_questions_native,
)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def partition(rows, workers):
    groups = group_by_video(rows)
    bins = [[] for _ in range(workers)]
    costs = [0] * workers
    for vid in sorted(groups, key=lambda k: (-len(groups[k]), k)):
        rank = min(range(workers), key=costs.__getitem__)
        bins[rank].append((vid, groups[vid]))
        costs[rank] += len(groups[vid])
    return bins


def read_rows(folder):
    return {p.stem: json.loads(p.read_text()) for p in folder.glob("*.json")}


def evaluate(args, rows):
    import torch
    if os.getenv("DIRECTME_GPU_CAP_MIB"):
        cap = int(os.environ["DIRECTME_GPU_CAP_MIB"]) * 1024 ** 2
        torch.cuda.set_per_process_memory_fraction(min(1., cap / torch.cuda.get_device_properties(0).total_memory))
    groups = partition(rows, args.workers)[args.rank]
    folder = args.output / "rows"
    folder.mkdir(exist_ok=True)
    pending = sum(not (folder / (r["qid"] + ".json")).exists() for _, rs in groups for r in rs)
    print(f"rank={args.rank} remaining={pending}", flush=True)
    if not pending:
        return
    clip, processor = load_clip(args.clip_model, device="cuda")
    vlm = VLMBackend("transformers", args.model, "", "", 32, 512, "cuda")
    start = time.monotonic()
    n = 0
    for vid, group in groups:
        todo = [r for r in group if not (folder / (r["qid"] + ".json")).exists()]
        if not todo:
            continue
        graph = load_graph(find_graph_for_uid(args.graphs_dir, vid), None)
        features, labels = {}, {}
        for r in todo:
            qid = r["qid"]
            print("start", qid, flush=True)
            ev = prepare_question_evidence(
                graph, dict(question=r["question"], video_uid=vid, options=r["options"],
                            question_timestamps=r["timestamp"]),
                language="en", frames_root=args.frames_root, input_fps=1,
                strict_causal=True, enhanced_retrieval=True, clean_prior=True,
                max_keyframes=128, temporal_backbone_ratio=.65,
                clip_model=clip, clip_processor=processor, clip_device="cuda",
                image_feat_cache=features, label_feat_cache=labels,
                time_view_prior=True, paired_prompt=True,
            )
            times = ev["frame_timestamps_s"]
            images = _load_frames(ev["frame_paths"])
            if (not images or len(images) != len(ev["frame_paths"]) or
                    len(images) != len(times) or min(times) < 0 or max(times) > r["timestamp"] + 1e-6):
                raise ValueError(f"Invalid frame evidence for {qid}")
            base, new = ev["baseline_prompt"], ev["prompt"]
            count = ev["intent"]["wants_count"]
            if count and base != new:
                raise ValueError(f"Count prompt changed for {qid}")
            logits = None
            if count and five_number_options(r["options"]) is not None:
                before, logits = vlm.answer(base, images, return_letter_scores=True)
                if not logits:
                    raise ValueError(f"Missing count logits for {qid}")
            else:
                before = vlm.answer(base, images)
            after = before if base == new else vlm.answer(new, images)
            row = dict(r, raw_before=before, raw_after=after, changed=base != new,
                       prompt_sha256=[digest(base), digest(new)], letter_logits=logits,
                       frame_timestamps_s=times, num_keyframes=len(images),
                       paths_sha256=digest(json.dumps(ev["frame_paths"])),
                       matched_count=ev["matched_count"], zero_retrieval=ev["zero_retrieval"])
            tmp = folder / (qid + ".part")
            tmp.write_text(json.dumps(row, ensure_ascii=False, allow_nan=False))
            tmp.replace(folder / (qid + ".json"))
            del images
            n += 1
            print(f"done {n}/{pending} {qid} frames={len(times)} changed={base != new} "
                  f"elapsed={time.monotonic()-start:.1f} peakMiB={torch.cuda.max_memory_allocated()//2**20}", flush=True)


def score(rows):
    def arm(field):
        out = []
        for r in rows:
            pred = parse_option_from_answer(r[field])
            out.append(dict(r, predicted_label=pred, raw_answer=r[field],
                            query_timestamp=r["timestamp"], correct=pred == r["answer_label"]))
        return out

    def compare(left, right):
        return dict(total=len(left), before=sum(r["correct"] for r in left),
                    after=sum(r["correct"] for r in right),
                    gains=sum(not a["correct"] and b["correct"] for a, b in zip(left, right)),
                    losses=sum(a["correct"] and not b["correct"] for a, b in zip(left, right)))

    a, b = arm("raw_before"), arm("raw_after")
    result = dict(raw=compare(a, b), prompts_changed=sum(r["changed"] for r in rows))
    result["categories"] = {}
    for category in sorted(set(r["category"] for r in rows)):
        result["categories"][category] = compare(*[
            [r for r in group if r["category"] == category] for group in (a, b)])
    for group in (a, b):
        _apply_count_letter_debias(group)
    result["count_letter_debias"] = compare(a, b)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("qa-dir", "model", "graphs-dir", "frames-root", "clip-model"):
        p.add_argument("--" + flag, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if not 0 <= args.rank < args.workers:
        p.error("invalid rank or workers")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load_questions_native(args.qa_dir)
    expected = {r["qid"]: r for r in rows}
    if (len(expected) != 8114 or len(rows) != len(expected) or len(group_by_video(rows)) != 532
            or any(not q or Path(q).name != q for q in expected)):
        raise ValueError("Expected 8114 unique question IDs and 532 videos")
    spec = {k: v for k, v in vars(args).items() if k not in ("rank", "summarize", "output")}
    spec["data"] = digest(json.dumps(rows, sort_keys=True))
    spec["implementation"] = digest(Path(__file__).read_text() +
                                    Path(prepare_question_evidence.__code__.co_filename).read_text())
    config = args.output / "protocol.json"
    tmp = config.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(spec, indent=2))
    try:
        os.link(tmp, config)
    except FileExistsError:
        pass
    finally:
        tmp.unlink()
    if json.loads(config.read_text()) != spec:
        raise ValueError("Different input or protocol, use a separate output directory")
    if not args.summarize:
        evaluate(args, rows)
        return
    saved = read_rows(args.output / "rows")
    if saved.keys() != expected.keys():
        raise ValueError(f"Expected exact qid set; found {len(saved)} rows")
    for key, ref in expected.items():
        r = saved[key]
        if (any(r[k] != v for k, v in ref.items()) or not r["frame_timestamps_s"] or
                max(r["frame_timestamps_s"]) > r["timestamp"] + 1e-6 or
                (not r["changed"] and r["raw_before"] != r["raw_after"])):
            raise ValueError(f"Invalid record {key}")
    result = score([saved[k] for k in expected])
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    (args.output / "summary.json").write_text(text)


if __name__ == "__main__":
    main()
