"""Offline count calibration for completed UCS-Bench public evaluator shards.

    python -m tools.calibrate_count_logits results/labelclip_full_s0?.json \
        --reference ucsbench_output/full2026/final_debias_s??.json \
        --expect-questions 8114 --expect-videos 532 --out results/calibrated.json

Only rows with captured numeric option scores are changed. For each video,
subtract the per-letter mean logit from all OTHER videos before argmax.
This uses unlabeled evaluation-set statistics. For fixed calibration, pass
--fit-videos with a JSON list of video IDs. Those videos are excluded from
the reported evaluation. No VLM calls, ground-truth fitting or in-place writes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from directme.eval.count_center import calibrate


def load_shards(files: list[Path], *, reference: bool = False) -> dict[str, dict]:
    """Require disjoint question IDs and a single inference configuration."""
    rows = {}
    signature = None
    for path in files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        batch = doc["details"] if reference else doc["predictions"]
        if not reference:
            if not doc.get("complete") or doc["n_questions"] != len(batch):
                raise ValueError(f"Incomplete shard: {path}")
            current = (doc["model"], doc["backend"], doc["config"])
            if signature is not None and current != signature:
                raise ValueError(f"Mixed configurations: {path}")
            signature = current
        for row in batch:
            qid = row["qid"]
            if not qid or not row["video_uid"] or qid in rows:
                raise ValueError(f"Missing ID or duplicate qid: {qid!r} in {path}")
            if row["predicted_label"] not in row["options"]:
                raise ValueError(f"Invalid prediction for {qid}")
            row.pop("spatial_items", None)
            rows[qid] = row
    return rows


def report(rows, preds, bias, reference=None):
    if reference is not None and rows.keys() != reference.keys():
        raise ValueError("Reference and candidate qid sets differ")
    predictions = []
    wins = losses = correct = scored = 0
    for qid, pred in preds.items():
        r = rows[qid]
        key = r["answer_label"]
        if key not in r["options"]:
            raise ValueError(f"Invalid answer key for {qid}")
        hit = pred == key
        correct += hit
        eligible = r.get("letter_logits") is not None
        scored += eligible
        if reference is not None:
            ref = reference[qid]
            for field in ("question", "options", "video_uid", "answer_label"):
                if ref[field] != r[field]:
                    raise ValueError(f"Reference mismatch for {qid}: {field}")
            old = ref["predicted_label"] == key
            wins += int(hit and not old)
            losses += int(old and not hit)
        predictions.append({"qid": qid, "video_uid": r["video_uid"], "predicted_label": pred,
                            "correct": hit, "calibrated": eligible})
    summary = {
        "videos": len({r["video_uid"] for r in predictions}),
        "questions": len(predictions), "calibrated": scored, "correct": correct,
        "accuracy": correct / len(predictions),
    }
    if reference is not None:
        summary.update(reference_correct=correct - wins + losses, wins=wins, losses=losses)
    return {"summary": summary, "offsets_ABCDE": {u: x.tolist() for u, x in bias.items()},
            "predictions": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("shards", nargs="+", type=Path)
    parser.add_argument("--reference", nargs="+", type=Path, help="Internal evaluator shards")
    parser.add_argument("--fit-videos", type=Path, help="Fit on these videos and score the rest")
    parser.add_argument("--expect-questions", type=int, help="Expected input question count")
    parser.add_argument("--expect-videos", type=int, help="Expected input video count")
    parser.add_argument("--out", type=Path, help="New JSON file for summary, offsets and predictions")
    args = parser.parse_args()
    rows = load_shards(args.shards)
    if args.expect_questions is not None and len(rows) != args.expect_questions:
        parser.error(f"Found {len(rows)} input questions")
    n_videos = len({r["video_uid"] for r in rows.values()})
    if args.expect_videos is not None and n_videos != args.expect_videos:
        parser.error(f"Found {n_videos} input videos")
    fit = None
    if args.fit_videos:
        fit = set(json.loads(args.fit_videos.read_text(encoding="utf-8")))
    preds, bias = calibrate(rows, fit)
    ref = load_shards(args.reference, reference=True) if args.reference else None
    result = report(rows, preds, bias, ref)
    result.update(method="leave_one_video_out" if fit is None else "fixed_videos",
                  fit_videos=sorted(fit or []), inputs=[str(p) for p in args.shards],
                  reference=[str(p) for p in args.reference or []])
    print(json.dumps(result["summary"], indent=2))
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
