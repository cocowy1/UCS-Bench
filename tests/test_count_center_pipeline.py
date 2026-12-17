"""Check formal single-run and multi-GPU count centering without loading weights."""
import json
from copy import deepcopy
from pathlib import Path

import pytest

from directme.eval.count_center import apply_count_center
from examples import evaluate_ucsbench_vlm as public


def sample():
    rows = []
    for video, bias, second in (("v1", 2, 1.5), ("v2", 5, 0.5), ("v3", 6, 2)):
        for i in range(30):
            rows.append({
                "qid": f"{video}:{i}",
                "video_uid": video,
                "query_timestamp": i,
                "question": "How many cups have I seen?",
                "options": dict(zip("ABCDE", ("one", "two", "three", "four", "five"))),
                "answer_label": "B", "predicted_label": "A", "raw_answer": "A",
                "letter_logits": dict(zip("ABCDE", (bias, second, 0, 0, 0))),
                "correct": False, "num_keyframes": 1,
            })
    return rows


def setup_merge(tmp_path):
    args = public.build_parser().parse_args([
        "--backend", "transformers", "--graphs-dir", "dummy", "--count-logit-center",
        "--out", str(tmp_path / "output.json"),
    ])
    rows = sample()
    args.merge_shards = []
    for i in range(3):
        batch = rows[i * 30:(i + 1) * 30]
        doc = public.build_report(args, batch, {"complete": True, "n_questions": len(batch)})
        path = tmp_path / f"part{i}.json"
        path.write_text(json.dumps(doc))
        args.merge_shards.append(path)
    return args, rows


def test_full_run_matches_merge_and_keeps_raw(tmp_path):
    args, rows = setup_merge(tmp_path)
    args.merge_shards.reverse()
    assert public._merge_centered(args, rows) == 0
    merged = json.loads(Path(args.out).read_text())
    assert merged["raw_summary"]["n_correct"] == 0
    assert merged["n_correct"] == 30
    assert merged["count_letter_debias"]["n_scored"] == 90
    assert merged["predictions"][0]["predicted_label_nodebias"] == "A"
    assert merged["predictions"][0]["correct_nodebias"] is False
    assert merged["predictions"][0]["raw_answer"] == "A"
    apply_count_center(rows, correct_key="correct")
    assert rows == merged["predictions"]
    # Re-apply via the internal evaluator's schema, with originals restored.
    internal = sample()
    for row in internal:
        row["is_correct"] = row.pop("correct")
    first = apply_count_center(internal)
    once = deepcopy(internal)
    assert first == apply_count_center(internal)
    assert internal == once
    assert first == merged["count_letter_debias"]
    assert [r["is_correct"] for r in internal] == [r["correct"] for r in rows]


@pytest.mark.parametrize("error", ["missing", "duplicate", "config", "empty", "logits", "mismatch"])
def test_bad_merges_are_rejected(tmp_path, error):
    args, rows = setup_merge(tmp_path)
    file = args.merge_shards[0]
    shard = json.loads(file.read_text())
    if error == "missing":
        args.merge_shards.pop()
    elif error == "duplicate":
        args.merge_shards.append(file)
    elif error == "config":
        shard["config"]["max_image_size"] = 768
    elif error == "empty":
        shard["predictions"][0]["num_keyframes"] = 0
    elif error == "logits":
        shard["predictions"][0]["letter_logits"] = None
    elif error == "mismatch":
        shard["predictions"][0]["question"] = "Wrong input"
    file.write_text(json.dumps(shard))
    with pytest.raises(ValueError):
        public._merge_centered(args, rows)
    assert not Path(args.out).exists()


def test_no_api_fallback_for_center():
    args = public.build_parser().parse_args([
        "--backend", "openai", "--graphs-dir", "dummy", "--count-logit-center",
    ])
    with pytest.raises(SystemExit, match="local Transformers"):
        public.run(args)


def test_resuming_completed_run_restores_raw_summary():
    rows = sample()
    raw = deepcopy(rows)
    apply_count_center(rows, correct_key="correct")
    assert public._summarise(rows)["n_correct"] == 30
    public._restore_raw_answers(rows)
    assert rows == raw


def test_original_experiment_config_must_have_disabled_switches(tmp_path):
    args, _ = setup_merge(tmp_path)
    settings = public.build_report(args, [], {})
    saved = deepcopy(settings)
    saved["config"].update(event_time_anchor=False, count_retrieval_bypass=False)
    assert public._matches_settings(saved, settings)
    saved["config"]["event_time_anchor"] = True
    assert not public._matches_settings(saved, settings)
