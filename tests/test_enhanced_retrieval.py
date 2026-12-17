"""Unit tests for v0.7 vocabulary-aware retrieval, ego trajectory summary, and hybrid frame helpers."""

from __future__ import annotations

import numpy as np
import pytest

from directme.eval.eval_ucsbench import (
    _select_recent_anchor_paths,
    _sort_paths_chronologically,
    _uniform_sample_inclusive,
    build_directme_prior_text,
    collect_keyframe_paths,
    parse_option_from_answer,
)
from directme.geometry.poses import SE3
from directme.retrieval.query_parser import expand_intent_labels, label_tokens_from_node_label
from directme.retrieval.retriever import GraphRetriever, summarize_ego_trajectory


def _make_pose_at(x: float, z: float, yaw_deg: float = 0.0) -> list[list[float]]:
    rad = np.deg2rad(yaw_deg)
    # Right-handed rotation around +y (down): positive yaw turns +z toward +x (right).
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return [
        [c, 0.0, s, x],
        [0.0, 1.0, 0.0, 0.0],
        [-s, 0.0, c, z],
        [0.0, 0.0, 0.0, 1.0],
    ]


def test_label_expansions_and_node_tokens():
    assert "couch" in expand_intent_labels(["sofa"])
    assert "refrigerator" in expand_intent_labels(["fridge"])
    assert "sneakers" in expand_intent_labels(["shoe"])
    assert "apple" in expand_intent_labels(["fruit"])

    assert label_tokens_from_node_label("Bowl/Basin") == ["bowl", "basin"]
    assert "trash can" in label_tokens_from_node_label("Trash bin Can")
    assert "table" in label_tokens_from_node_label("Dining Table")
    assert label_tokens_from_node_label("Horse") == ["horse"]


def test_vocab_match_bridges_alias_and_objects365_labels(identity_pose):
    from graph_factories import make_graph, make_node, make_obs

    couch_obs = [make_obs(t, t, p_world=(1.0, 0.0, 2.0), track_id="t1", label="Couch", keyframe_path=f"f{t}.png") for t in range(3)]
    fridge_obs = [make_obs(t, t, p_world=(-1.0, 0.0, 3.0), track_id="t2", label="Refrigerator", keyframe_path=f"g{t}.png") for t in range(3)]
    horse_obs = [make_obs(t, t, p_world=(0.0, 0.0, 4.0), track_id="t3", label="Horse", keyframe_path=f"h{t}.png") for t in range(3)]
    person_obs = [make_obs(t, t, p_world=(0.5, 0.0, 1.5), track_id="t4", label="Person", keyframe_path=f"p{t}.png") for t in range(3)]

    graph = make_graph([
        make_node("n1", "Couch", couch_obs, color="gray"),
        make_node("n2", "Refrigerator", fridge_obs, color="white"),
        make_node("n3", "Horse", horse_obs, color="brown"),
        make_node("n4", "Person", person_obs, color="black"),
    ])

    ret = GraphRetriever(graph, strict_causal=True, soft_scoring=True, vocab_match=True)

    # Canonical alias expansion: "sofa" -> Couch, "refrigerator" -> Refrigerator
    ctx_sofa = ret.retrieve("Where is the sofa?", identity_pose, top_k=8, as_of_timestamp=10.0)
    assert ctx_sofa.items[0].node.semantic_label == "Couch"
    assert ctx_sofa.items[0].match_type == "matched"

    ctx_fridge = ret.retrieve("Where is the refrigerator?", identity_pose, top_k=8, as_of_timestamp=10.0)
    assert ctx_fridge.items[0].node.semantic_label == "Refrigerator"
    assert ctx_fridge.items[0].match_type == "matched"

    # Dynamic Objects365 label not in OBJECT_ALIASES: "horse" -> Horse
    ctx_horse = ret.retrieve("What color is the horse?", identity_pose, top_k=8, as_of_timestamp=10.0)
    assert ctx_horse.items[0].node.semantic_label == "Horse"
    assert ctx_horse.items[0].match_type == "matched"

    # Person synonym: "girl" -> Person
    ctx_girl = ret.retrieve("Where is the girl in white clothes?", identity_pose, top_k=8, as_of_timestamp=10.0)
    assert ctx_girl.items[0].node.semantic_label == "Person"
    assert ctx_girl.items[0].match_type == "matched"

    # Option-aware matching: question names no objects, options name "horse"
    ctx_opt = ret.retrieve(
        "What did I see?",
        identity_pose,
        top_k=8,
        as_of_timestamp=10.0,
        options_text="A. A horse. B. A bicycle.",
    )
    assert ctx_opt.items[0].node.semantic_label == "Horse"
    assert ctx_opt.items[0].match_type == "option_match"

    # Positive-only keyframe collection excludes weak fallback items
    ctx_none = ret.retrieve("Where is the submarine?", identity_pose, top_k=8, as_of_timestamp=10.0)
    assert all(it.match_type == "fallback" for it in ctx_none.items)
    assert collect_keyframe_paths(ctx_none, positive_only=True) == []


def test_ego_trajectory_summary_detects_turns_and_distance():
    timeline = []
    # 0..10s: walk straight forward along +z (0..5m)
    for t in range(0, 11):
        timeline.append({"timestamp": float(t), "T_world_from_camera": _make_pose_at(0.0, t * 0.5, yaw_deg=0.0)})
    # 11..20s: turn right 90 deg and walk along +x
    for t in range(11, 21):
        timeline.append({"timestamp": float(t), "T_world_from_camera": _make_pose_at((t - 10) * 0.5, 5.0, yaw_deg=90.0)})

    txt = summarize_ego_trajectory(timeline, [{"scene_tag": "hallway"}, {"scene_tag": "kitchen"}])
    assert "Ego trajectory (0..20s)" in txt
    assert "turned right" in txt
    assert "hallway -> kitchen" in txt


def test_chronological_and_anchor_frame_helpers():
    frames = [f"/tmp/vid/frame_{i:06d}.png" for i in range(100)]
    recent = _select_recent_anchor_paths(frames, 4)
    assert recent[-1] == frames[-1]
    assert len(recent) == 4

    backbone = _uniform_sample_inclusive(frames, 10)
    assert backbone[0] == frames[0]
    assert backbone[-1] == frames[-1]
    assert len(backbone) == 10

    shuffled = [frames[50], frames[2], frames[99], frames[2], frames[10]]
    assert _sort_paths_chronologically(shuffled) == [frames[2], frames[10], frames[50], frames[99]]


def test_enhanced_prior_text_suppresses_weak_clutter():
    weak_items = [
        {"label": "Spoon", "relation": "left", "distance_m": 8.0, "reachable": True, "match_type": "fallback", "obs_count": 1, "natural_language": "8.0 m to your left"},
    ]
    txt = build_directme_prior_text(weak_items, enhanced=True, ego_summary="Ego trajectory (0..10s): total path ~2.0m.")
    assert "Spoon" not in txt
    assert "Ego trajectory" in txt


def test_clean_prior_removes_within_reach_and_one_sided_comparison_bias():
    # Reachability question must NOT emit "within reach" or "reachable=True"
    items = [
        {"label": "Trash bin Can", "relation": "front", "distance_m": 2.2, "reachable": True, "match_type": "matched",
         "reliability": 0.85, "obs_count": 5, "first_seen_s": 10.0, "last_seen_s": 20.0,
         "natural_language": "2.2 m directly in front of you (within reach)"},
    ]
    txt_reach = build_directme_prior_text(
        items, clean_prior=True, question="Can I reach the trash can now?"
    )
    assert "within reach" not in txt_reach.lower()
    assert "reachable=true" not in txt_reach.lower()

    # Distance comparison with only 1 matched label must NOT emit one-sided distance
    txt_comp = build_directme_prior_text(
        items, clean_prior=True, question="Which is closer to me, the microwave or the trash can?"
    )
    assert "approx_dist" not in txt_comp


def test_parse_option_from_cot_answer():
    assert parse_option_from_answer("Option A says left, Option B says right. Looking at the final frame, it is right.\nFinal Answer: B") == "B"
    assert parse_option_from_answer("The answer is **C**.") == "C"
    assert parse_option_from_answer("D") == "D"
    assert parse_option_from_answer("A. To your left") == "A"


def test_clip_label_query_texts_deduplicates_and_caps():
    from directme.eval.eval_ucsbench import clip_label_query_texts

    out = clip_label_query_texts("Where is the bucket?", ["Bucket", "bucket", "Mop"], intent_labels=["Chair"], max_labels=2)
    assert out[0] == "Where is the bucket?"
    assert out[1:] == ["a photo of chair", "a photo of bucket"]


def test_clip_score_paths_takes_best_of_multiple_queries(tmp_path, monkeypatch):
    import torch
    from PIL import Image
    import directme.eval.eval_ucsbench as E

    paths = []
    for name in ("f0", "f1"):
        p = tmp_path / f"{name}.png"
        Image.new("RGB", (4, 4)).save(p)
        paths.append(str(p))

    # query 1 matches image 1, query 2 matches image 2
    monkeypatch.setattr(E, "_clip_encode_text", lambda texts, *_a, **_k: torch.tensor([[1.0, 0.0]]) if len(texts) == 1 else torch.tensor([[1.0, 0.0], [0.0, 1.0]]))

    class _M:
        def get_image_features(self, **_kw):
            return torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    class _P:
        def __call__(self, **_kw):
            return self
        def to(self, _device):
            return {}
    valid, scores = E.clip_score_paths(["q1", "q2"], paths, _M(), _P(), device="cpu")
    assert valid == paths
    assert scores == pytest.approx([1.0, 1.0])
    # a single query must not see the other image's match
    _, single = E.clip_score_paths("q1", paths, _M(), _P(), device="cpu")
    assert single[0] == pytest.approx(1.0) and single[1] == pytest.approx(0.0, abs=1e-6)


def test_hybrid_frames_never_take_post_question_keyframes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PIL import Image
    import directme.eval.eval_ucsbench as E

    causal, future = [], []
    for i in (1, 2):
        p = tmp_path / f"frame_{i:06d}.png"
        Image.new("RGB", (2, 2)).save(p)
        causal.append(str(p))
    p = tmp_path / "frame_999999.png"
    Image.new("RGB", (2, 2)).save(p)
    future.append(str(p))

    item = SimpleNamespace(keyframes=causal + future, match_type="matched")
    ctx = SimpleNamespace(items=[item])
    monkeypatch.setattr(E, "clip_rerank_paths", lambda question, keyframe_paths, **_kw: list(keyframe_paths))

    picked, n_graph, _ = E.select_hybrid_frames(
        ctx, "q", budget=8, causal_frames=causal, temporal_backbone_ratio=0.0,
        clip_model=object(), clip_processor=object(),
    )
    assert future[0] not in picked
    assert all(p in causal for p in picked)
    # the causal frames arrive through the recent-anchor block, so no graph slot is needed
    assert n_graph == 0
