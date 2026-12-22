"""Streaming inference with a fixed synthetic prior and a query-time graph view.

This operates on the paper's offline graph cache. It cannot undo upstream pose
estimation or recover historical observations evicted by the cache writer.
"""
from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass
from random import Random

from directme.eval.count_debias import LETTERS, five_number_options
from directme.retrieval.query_parser import parse_query


def synthetic_questions(seed=17):
    """Twenty generic prompts with all five cyclic option orders per prompt."""
    rng = Random(seed)
    words = ["Zero.", "One.", "Two.", "Three.", "Four.", "Five."]
    templates = ("How many %s are there?", "How many different %s have I seen so far?",
                 "How many %s can I see now?", "How many %s were on my left?")
    for i in range(20):
        question = templates[i // 5] % ("cups", "balls", "chairs", "boxes", "people")[i % 5]
        values = words[1:6] if i % 2 == 0 else words[:5]
        rng.shuffle(values)
        for k in range(5):
            yield question, dict(zip(LETTERS, values[k:] + values[:k]))


def numeric_count(question, options):
    return five_number_options(options) is not None and parse_query(question).wants_count


def vector(logits):
    if not isinstance(logits, dict) or set(logits) != set(LETTERS):
        raise ValueError("Expected all five A-E logits")
    scores = tuple(float(logits[k]) for k in LETTERS)
    if not all(map(math.isfinite, scores)):
        raise ValueError("Nonfinite option score")
    return scores


@dataclass(frozen=True)
class FrozenCount:
    bias: tuple[float, ...]

    @classmethod
    def from_probes(cls, text, gray, seed=17):
        """Only accept the synthetic prompts in their pre-generated order."""
        totals = [0.] * 5
        prompts = list(synthetic_questions(seed))
        for group in (text, gray):
            for (q, opts), row in zip(prompts, group, strict=True):
                if (row["question"], row["options"]) != (q, opts):
                    raise ValueError("Unexpected calibration prompt")
                values = vector(row["scores"])
                mean = sum(values) / 5
                for i, v in enumerate(values):
                    totals[i] += v - mean
        return cls(tuple(v / (2 * len(prompts)) for v in totals))

    def predict(self, question, options, raw_letter, logits):
        """No video ID, batch state, answer key, or question type is needed."""
        if raw_letter not in options:
            raise ValueError("Unknown raw answer")
        if not numeric_count(question, options):
            return raw_letter
        values = vector(logits)
        return LETTERS[max(range(5), key=lambda j: values[j] - self.bias[j])]


def prefix_graph(graph, timestamp):
    """Expose only timestamped history to the clean-prior evaluator at 1 fps.

    Keep the spawn label even when all retained observations are later than
    the question. Such nodes can match vocabulary, but have zero reliability,
    no spatial prior and no candidate frames. Never load their final position.
    """
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("Invalid question timestamp")
    view = copy(graph)
    view.metadata = {
        key: [r for r in graph.metadata.get(key, []) if float(r["timestamp"]) <= timestamp]
        for key in ("ego_pose_timeline", "place_visit_timeline")
    }
    view.nodes = {}
    view.edges = []
    view.place_nodes = {}
    for key, node in graph.nodes.items():
        if node.first_seen is None or not node.first_seen <= timestamp:
            continue
        n = copy(node)
        n.observations = [o for o in node.observations if o.timestamp <= timestamp]
        n.updated_at = max((o.timestamp for o in n.observations), default=node.first_seen)
        n.track_ids = [o.track_id for o in n.observations if o.track_id]
        n.keyframes = []  # No fallback to the full-history diversity selector.
        n.attributes = {k: node.attributes[k] for k in ("color", "is_movable", "scene_tag")
                        if k in node.attributes}
        view.nodes[key] = n
    return view
