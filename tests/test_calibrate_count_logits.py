"""Regression tests for the offline UCS-Bench logit calibration."""
import json
from copy import deepcopy

import numpy as np
import pytest

from tools.calibrate_count_logits import calibrate, load_shards, report


def dataset():
    rows = {}
    for uid, bias in (("one", 4), ("two", 2), ("three", 6)):
        for i in range(50):
            qid = f"{uid}-{i}"
            rows[qid] = {
                "qid": qid,
                "video_uid": uid,
                "question": "How many?",
                "options": dict(zip("ABCDE", ("one", "two", "three", "four", "five"))),
                "letter_logits": dict(zip("ABCDE", (bias, 1, 0, 0, 0))),
                "predicted_label": "A",
                "answer_label": "A",
            }
    return rows


def test_video_exclusion_and_order_invariance():
    rows = dataset()
    original = deepcopy(rows)
    preds, offsets = calibrate(rows)
    assert rows == original
    expected = np.array([3, 1, 0, 0, 0])
    np.testing.assert_allclose(offsets["three"], expected - expected.mean())
    assert preds["three-1"] == "A"
    assert preds["two-1"] == "B"
    for row in rows.values():
        del row["answer_label"]
        row["predicted_label"] = "E"
        row["qtype"] = "OTHER"
    assert calibrate(dict(reversed(list(rows.items()))))[0] == preds
    rows["one-0"]["letter_logits"]["E"] = 1000
    assert calibrate(rows)[0]["one-1"] == preds["one-1"]
    np.testing.assert_array_equal(calibrate(rows)[1]["one"], offsets["one"])


def test_fixed_calibration_skips_fit_videos_and_preserves_unscored():
    rows = dataset()
    rows["one-1"]["letter_logits"] = None
    preds, offsets = calibrate(rows, {"three"})
    assert len(preds) == 100
    assert preds["one-1"] == "A"
    assert preds["one-2"] == "B"
    assert "three-0" not in preds
    np.testing.assert_array_equal(offsets["one"], offsets["two"])
    summary = report(rows, preds, offsets, rows)["summary"]
    assert summary == dict(questions=100, videos=2, correct=1, accuracy=0.01, calibrated=99,
                           reference_correct=100, wins=0, losses=99)
    with pytest.raises(ValueError, match="proper subset"):
        calibrate(rows, {"missing"})


def test_reject_bad_inputs():
    rows = dataset()
    preds, offsets = calibrate(rows)
    ref = deepcopy(rows)
    ref["one-1"]["question"] = "Different"
    with pytest.raises(ValueError, match="mismatch"):
        report(rows, preds, offsets, ref)
    del ref["one-1"]
    with pytest.raises(ValueError, match="qid sets"):
        report(rows, preds, offsets, ref)
    with pytest.raises(ValueError, match="outside video"):
        calibrate({q: r for q, r in rows.items() if r["video_uid"] == "one"})
    rows["one-1"]["letter_logits"]["B"] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        calibrate(rows)
    del rows["one-1"]["letter_logits"]["B"]
    with pytest.raises(ValueError, match="Invalid numeric"):
        calibrate(rows)


def test_shards_reject_duplicates_mixed_configs_and_partial_results(tmp_path):
    rows = dataset()
    p, q = tmp_path / "a.json", tmp_path / "b.json"
    doc = dict(model="test", backend="transformers", config={}, complete=True,
               n_questions=1, predictions=[rows["one-0"]])
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="duplicate"):
        load_shards([p, p])
    q.write_text(json.dumps(dict(doc, model="other")))
    with pytest.raises(ValueError, match="Mixed"):
        load_shards([p, q])
    q.write_text(json.dumps(dict(doc, complete=False)))
    with pytest.raises(ValueError, match="Incomplete"):
        load_shards([q])
