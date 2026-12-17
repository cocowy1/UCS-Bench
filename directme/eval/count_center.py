"""Cross-video calibration of first-step count logits, shared by both evaluators."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from directme.eval.count_debias import LETTERS, MIN_ROWS_FOR_FIT, five_number_options


def offsets(scores: np.ndarray, videos: list[str], fit_videos: set[str] | None) -> dict:
    """Fit using just a score matrix and video IDs, with equal weight per question."""
    totals = defaultdict(lambda: np.zeros(len(LETTERS)))
    counts = defaultdict(int)
    for uid, scores_i in zip(videos, scores, strict=True):
        if fit_videos is None or uid in fit_videos:
            totals[uid] += scores_i - scores_i.mean()
            counts[uid] += 1
    total = sum(totals.values(), start=np.zeros(len(LETTERS)))
    n = sum(counts.values())
    result = {}
    for uid in sorted(set(videos)):
        if fit_videos is not None and uid in fit_videos:
            continue
        size = n - counts[uid]
        if size < MIN_ROWS_FOR_FIT:
            raise ValueError(f"Only {size} calibration rows outside video {uid}")
        result[uid] = (total - totals[uid]) / size
    return result


def calibrate(rows: dict[str, dict], fit_videos: set[str] | None = None) -> tuple[dict, dict]:
    """Return predicted labels and offsets. No scoring fields enter the calculation."""
    if fit_videos is not None:
        known = {r["video_uid"] for r in rows.values()}
        if not fit_videos or not fit_videos < known:
            raise ValueError("Calibration IDs must be a nonempty proper subset of input videos")
    scores = {}
    preds = {}
    for qid, row in sorted(rows.items()):
        if fit_videos is None or row["video_uid"] not in fit_videos:
            preds[qid] = row["predicted_label"]
        logits = row.get("letter_logits")
        if logits is None:
            continue
        if (not isinstance(logits, dict) or set(logits) != set(LETTERS)
                or five_number_options(row["options"]) is None):
            raise ValueError(f"Invalid numeric option scores for {qid}")
        values = np.array([float(logits[letter]) for letter in LETTERS])
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite scores for {qid}")
        scores[qid] = values
    if not scores.keys() & preds.keys():
        raise ValueError("No eligible evaluation logits")
    videos = [rows[q]["video_uid"] for q in scores]
    bias = offsets(np.array(list(scores.values())), videos, fit_videos)
    for qid, values in scores.items():
        if qid in preds:
            uid = rows[qid]["video_uid"]
            preds[qid] = LETTERS[int(np.argmax(values - bias[uid]))]
    return preds, bias


def apply_count_center(rows: list[dict], *, correct_key: str = "is_correct") -> dict:
    """Apply once after collecting the full run. Preserve raw predictions on replay."""
    index = {r["qid"]: r for r in rows}
    if len(index) != len(rows) or not all(index) or not all(r.get("video_uid") for r in rows):
        raise ValueError("Count centering requires unique nonempty qids and video IDs")
    labels, bias = calibrate(index)
    changed = scored = 0
    for qid, row in index.items():
        if row.get("letter_logits") is None:
            continue
        scored += 1
        raw = row.setdefault("predicted_label_nodebias", row["predicted_label"])
        row.setdefault(correct_key + "_nodebias", row.get(correct_key))
        changed += int(labels[qid] != raw)
        row["predicted_label"] = labels[qid]
        key = row.get("answer_label")
        row[correct_key] = labels[qid] == key if key else None
    return {"method": "leave_one_video_out", "applied": True, "n_scored": scored,
            "n_changed": changed, "offsets_ABCDE": {u: x.tolist() for u, x in bias.items()}}
