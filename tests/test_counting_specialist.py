"""Unit tests for QCT 3D instance clustering, visual marks, and temporal peak selection."""

from __future__ import annotations

from PIL import Image

from directme.retrieval.counting import (
    annotate_image_with_cluster_boxes,
    classify_count_question,
    cluster_matched_nodes_3d,
    select_temporal_peak_indices,
)
from directme.retrieval.retriever import GraphRetriever


def test_classify_count_question():
    assert classify_count_question("How many buns are in the steamer now?") == "scoped_now"
    assert classify_count_question("How many stalks of peeled vegetables are left now?") == "scoped_now"
    assert classify_count_question("How many trash cans did I see?") == "cumulative"
    assert classify_count_question("How many times did I touch the statue's face?") == "times"
    assert classify_count_question("Where is the cup?") == "other"


def test_3d_clustering_merges_fragments_and_preserves_covisible_instances(identity_pose, tmp_path):
    from graph_factories import make_graph, make_node, make_obs

    # Create real dummy frame files so resolve_frame_path succeeds.
    f0 = tmp_path / "vid" / "frame_000001.png"
    f1 = tmp_path / "vid" / "frame_000005.png"
    f2 = tmp_path / "vid" / "frame_000020.png"
    f0.parent.mkdir(parents=True)
    for fp in (f0, f1, f2):
        Image.new("RGB", (200, 120), (30, 30, 30)).save(fp)

    def _obs(t, fi, p_world, track_id, bbox, kf):
        o = make_obs(t, fi, p_world=p_world, track_id=track_id, label="Cup", keyframe_path=kf)
        o.bbox = bbox
        return o

    # n1 & n2: SAME physical cup fragmented across two non-overlapping times 0.3m apart -> SHOULD MERGE
    n1 = make_node("n1", "Cup", [
        _obs(1.0, 1, (0.0, 0.0, 1.5), "t1", [10, 10, 50, 50], str(f0)),
        _obs(2.0, 2, (0.0, 0.0, 1.5), "t1", [12, 10, 52, 50], str(f0)),
    ])
    n2 = make_node("n2", "Cup", [
        _obs(5.0, 5, (0.3, 0.0, 1.5), "t2", [15, 10, 55, 50], str(f1)),
        _obs(6.0, 6, (0.3, 0.0, 1.5), "t2", [15, 10, 55, 50], str(f1)),
    ])
    # n3: SECOND cup co-visible at t=1s, 0.7m away (within radius_m=1.2m, > covis_sep_m=0.4m) -> MUST NOT MERGE
    n3 = make_node("n3", "Cup", [
        _obs(1.0, 1, (0.7, 0.0, 1.5), "t3", [90, 10, 130, 50], str(f0)),
        _obs(2.0, 2, (0.7, 0.0, 1.5), "t3", [90, 10, 130, 50], str(f0)),
    ])
    # n4: THIRD cup far away at t=20s -> DISTINCT cluster
    n4 = make_node("n4", "Cup", [
        _obs(20.0, 20, (4.0, 0.0, 1.5), "t4", [40, 20, 80, 60], str(f2)),
        _obs(21.0, 21, (4.0, 0.0, 1.5), "t4", [40, 20, 80, 60], str(f2)),
    ])

    graph = make_graph([n1, n2, n3, n4])
    ret = GraphRetriever(graph, strict_causal=True, soft_scoring=True, vocab_match=True)
    ctx = ret.retrieve("How many cups did I see?", identity_pose, top_k=32, as_of_timestamp=30.0)
    clusters, marks = cluster_matched_nodes_3d(ctx, as_of_timestamp=30.0, strict_causal=True, radius_m=1.2)

    assert len(clusters) == 3
    assert [c.cluster_id for c in clusters] == [1, 2, 3]
    assert str(f0) in marks and len(marks[str(f0)]) == 2

    # Visual annotation should draw onto a copy without raising or changing size
    orig = Image.open(f0)
    annotated = annotate_image_with_cluster_boxes(orig, marks[str(f0)])
    assert annotated.size == orig.size
    assert annotated.tobytes() != orig.tobytes()


def test_select_temporal_peak_indices_enforces_gap():
    scores = [0.1, 0.2, 0.9, 0.85, 0.2, 0.1, 0.1, 0.8, 0.75, 0.1, 0.1, 0.7, 0.1]
    peaks = select_temporal_peak_indices(scores, n_peaks=3, min_gap=4, window=0)
    assert peaks == [2, 7, 11]
    peaks_win = select_temporal_peak_indices(scores, n_peaks=2, min_gap=4, window=1)
    assert peaks_win == [1, 2, 3, 6, 7, 8]
