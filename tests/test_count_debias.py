"""Tests for directme/eval/count_debias.py (letter-position debiasing of counting answers)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from directme.eval.count_debias import (  # noqa: E402
    MIN_ROWS_FOR_FIT,
    apply_count_letter_debias,
    fit_letter_position_bias,
    five_number_options,
    word2num,
)

WORDS = ["zero", "one", "two", "three", "four", "five"]
BETA_TRUE = {"A": -0.45, "B": 0.65, "C": 0.60, "D": -0.22, "E": -0.58}


def _options(ns: list[int]) -> dict[str, str]:
    return {L: WORDS[ns[i]] + "." for i, L in enumerate("ABCDE")}


def test_word2num():
    assert word2num("Three.") == 3
    assert word2num("2") == 2
    assert word2num("once") == 1
    assert word2num("many") is None


def test_five_number_options():
    assert five_number_options(_options([1, 2, 3, 4, 5])) == [1, 2, 3, 4, 5]
    opts = _options([1, 2, 3, 4, 5])
    opts["B"] = "The red one."
    assert five_number_options(opts) is None  # a text option disqualifies the question
    assert five_number_options(None) is None


def _synthetic_rows(rng, n, noise):
    rows = []
    for _ in range(n):
        ns = list(rng.permutation(range(6))[:5])
        u = np.array([-0.3 * v + BETA_TRUE[L] + noise(rng) for v, L in zip(ns, "ABCDE")])
        rows.append({"options": _options(ns), "predicted_label": "ABCDE"[int(u.argmax())],
                     "answer_label": None, "letter_logits": None})
    return rows


def test_fit_recovers_planted_bias_under_logit_noise():
    """With Gumbel noise (the conditional-logit model's own noise) the fit is exact up to centering."""
    rng = np.random.default_rng(0)
    beta = fit_letter_position_bias(_synthetic_rows(rng, 1500, lambda r: r.gumbel(0, 1)))
    assert beta is not None
    for L in BETA_TRUE:
        assert abs(beta[L] - BETA_TRUE[L] - (beta["C"] - BETA_TRUE["C"])) < 0.15


def test_fit_preserves_ordering_under_gaussian_noise():
    """Under probit-style noise the scale is inflated but the letter ordering survives."""
    rng = np.random.default_rng(1)
    beta = fit_letter_position_bias(_synthetic_rows(rng, 1500, lambda r: r.normal(0, 1.5)))
    assert beta is not None
    assert sorted(beta, key=beta.get) == sorted(BETA_TRUE, key=BETA_TRUE.get)


def test_fit_needs_min_rows():
    rng = np.random.default_rng(2)
    assert fit_letter_position_bias(_synthetic_rows(rng, MIN_ROWS_FOR_FIT - 1, lambda r: 0.0)) is None


def test_apply_removes_positional_skew_and_keeps_originals():
    """The mechanism's defining property: the planted letter skew of the answer
    distribution collapses after correction. (A net accuracy gain on synthetic
    data is seed-dependent - the real-data gain is established by the held-out
    benchmark validation, not by this toy; see eval_ucsbench.py --help.)"""
    from collections import Counter

    rng = np.random.default_rng(3)
    details = []
    for _ in range(200):
        ns = list(rng.permutation(range(6))[:5])
        key = int(rng.integers(0, 5))
        u = np.array([-0.3 * ns[j] + BETA_TRUE["ABCDE"[j]] + (1.5 if j == key else 0.0) + rng.gumbel(0, 1)
                      for j in range(5)])
        pred = "ABCDE"[int(u.argmax())]
        details.append({"options": _options(ns), "answer_label": "ABCDE"[key],
                        "predicted_label": pred, "is_correct": pred == "ABCDE"[key],
                        "letter_logits": {L: float(u[j]) for j, L in enumerate("ABCDE")}})
    before_letters = Counter(r["predicted_label"] for r in details)
    meta = apply_count_letter_debias(details)
    assert meta["applied"] and meta["n_changed"] > 0
    after_letters = Counter(r["predicted_label"] for r in details)
    spread_before = max(before_letters.values()) - min(before_letters.values())
    spread_after = max(after_letters.values()) - min(after_letters.values())
    assert spread_after < spread_before / 2
    for r in details:
        assert r["predicted_label_nodebias"] is not None  # originals preserved
        assert r["is_correct"] == (r["predicted_label"] == r["answer_label"])


def test_apply_skips_small_runs():
    rng = np.random.default_rng(4)
    meta = apply_count_letter_debias(
        _synthetic_rows(rng, 10, lambda r: 0.0))
    assert meta["applied"] is False and "reason" in meta


def test_resume_reuses_raw_predictions():
    """A finished shard can be loaded again by the public --resume path."""
    from copy import deepcopy

    from examples.evaluate_ucsbench_vlm import _apply_count_letter_debias

    rows = []
    for i in range(MIN_ROWS_FOR_FIT):
        raw = "ABCDE"[i % 5]
        rows.append({
            "options": _options([(i + j) % 5 for j in range(5)]),
            "predicted_label": raw,
            "correct": raw == "A",
            "answer_label": "A",
            "letter_logits": {letter: float(letter == "B") for letter in "ABCDE"},
        })
    first = _apply_count_letter_debias(rows)
    assert first["n_changed"] > 0
    once = deepcopy(rows)
    second = _apply_count_letter_debias(rows)
    assert rows == once
    assert second == first
