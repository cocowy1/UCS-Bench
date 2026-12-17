"""Letter-position debiasing for five-option counting questions.

On questions whose five options are bare number words ("Two.", "Three.", ...) the
options are textually near-identical, and the VLM falls back to a positional
preference: measured on UCS-Bench v20 (Qwen3-VL-8B, final v0.8 configuration),
the option-letter utilities are about A -0.45 / B +0.65 / C +0.60 / D -0.22 /
E -0.57 (conditional logit fitted to the model's own predicted letters), the same
number is picked 2-4x more often at B/C than at A/E, and accuracy swings from
48-49% when the key sits at B/C to 22-32% at A/D/E even though the answer keys
are uniform over letters. Subtracting the fitted letter utility from the five
first-step option logits before argmax removes that bias:

    UCS-Bench v20 full set, 2,305 COUNT questions: 36.66% -> 41.08% (+4.4pp,
    +194/-92, McNemar p < 1e-4; every row corrected with parameters fitted on
    videos it does not belong to); benchmark 48.02% -> 49.25%. Zero extra
    forward passes - generate(..., output_scores=True) exposes the needed
    scores[0]. Fitting uses only the model's own predicted letters; answer keys
    never enter the fit, and the correction is applied only to number-word
    counting questions, where keys are position-uniform (on OTHER questions the
    key distribution itself is position-skewed, so those are never touched).
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np

NUMWORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "once": 1, "twice": 2,
}
LETTERS = "ABCDE"
#: Correct only runs that have at least this many scored count questions;
#: below it the five letter parameters are not reliably identified.
MIN_ROWS_FOR_FIT = 50


def word2num(text: str) -> int | None:
    t = str(text).lower().strip().rstrip(".")
    if t in NUMWORDS:
        return NUMWORDS[t]
    m = re.match(r"^(\d+)", t)
    return int(m.group(1)) if m else None


def five_number_options(options: dict[str, str] | None) -> list[int] | None:
    """The five options A..E as numbers; None unless all five are number words."""
    if not isinstance(options, dict):
        return None
    ns = []
    for L in LETTERS:
        if L not in options:
            return None
        n = word2num(options[L])
        if n is None:
            return None
        ns.append(n)
    return ns


def fit_letter_position_bias(rows: list[dict[str, Any]]) -> dict[str, float] | None:
    """Fit option-letter utilities from the model's own answers (no keys used).

    ``rows`` are result/detail dicts with ``options`` (letter -> text) and
    ``predicted_label``. A conditional logit with option utility
    alpha(number) + beta(letter) is fitted to the predicted letters; with the
    option-number composition roughly balanced over letters, beta identifies
    the positional preference. Returns {letter: utility} or None if too few rows.
    """
    obs: list[tuple[list[int], int]] = []
    for r in rows:
        ns = five_number_options(r.get("options"))
        pred = r.get("predicted_label")
        if ns is None or not pred or str(pred) not in LETTERS:
            continue
        obs.append((ns, LETTERS.index(str(pred))))
    if len(obs) < MIN_ROWS_FOR_FIT:
        return None

    nums = sorted({n for ns, _ in obs for n in ns})
    nidx = {n: i for i, n in enumerate(nums)}
    K, M = len(nums), len(LETTERS)
    feats = []
    for ns, c in obs:
        F = np.zeros((5, K + M))
        for j, n in enumerate(ns):
            F[j, nidx[n]] = 1.0
            F[j, K + j] = 1.0
        feats.append((F, c))

    w = np.zeros(K + M)
    lr = 5.0
    for _ in range(6000):
        g = np.zeros(K + M)
        for F, c in feats:
            z = F @ w
            z -= z.max()
            p = np.exp(z)
            p /= p.sum()
            g += F[c] - F.T @ p
        w += lr * g / len(feats)
    w[K:] -= w[K:].mean()
    return {L: float(w[K + i]) for i, L in enumerate(LETTERS)}


def debias_letter(letter_logits: dict[str, float], beta: dict[str, float]) -> str:
    """argmax over letters after subtracting the fitted positional utility."""
    return LETTERS[int(np.argmax([float(letter_logits[L]) - beta[L] for L in LETTERS]))]


def apply_count_letter_debias(details: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Correct the letter-position bias in a finished run's detail rows, in place.

    Rows that carry ``letter_logits`` (captured at generation time when the
    evaluator ran with ``--count_letter_debias``) get ``predicted_label`` /
    ``is_correct`` recomputed; the uncorrected values are kept as
    ``predicted_label_nodebias`` / ``is_correct_nodebias``. Returns a small
    metadata dict (or the reason it was skipped).
    """
    scored = [r for r in details if isinstance(r.get("letter_logits"), dict) and len(r["letter_logits"]) == 5]
    # --resume can mix a previously corrected checkpoint with fresh answers.
    # Fit on the original model decisions and keep their provenance intact.
    fit_rows = [
        {"options": r.get("options"),
         "predicted_label": r.get("predicted_label_nodebias", r.get("predicted_label"))}
        for r in scored
    ]
    beta = fit_letter_position_bias(fit_rows)
    if beta is None:
        return {"applied": False, "reason": f"fewer than {MIN_ROWS_FOR_FIT} scored count rows", "n_scored": len(scored)}

    flipped = same = 0
    for r in scored:
        new = debias_letter(r["letter_logits"], beta)
        if "predicted_label_nodebias" not in r:
            r["predicted_label_nodebias"] = r.get("predicted_label")
            r["is_correct_nodebias"] = r.get("is_correct")
        if new != r["predicted_label_nodebias"]:
            flipped += 1
        else:
            same += 1
        r["predicted_label"] = new
        gt = r.get("answer_label")
        r["is_correct"] = (new == gt) if (new and gt) else None
    return {"applied": True, "beta": beta, "n_scored": len(scored), "n_changed": flipped, "n_kept": same}
