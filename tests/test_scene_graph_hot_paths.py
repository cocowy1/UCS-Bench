"""Equivalence tests for the vectorised / cached hot paths of the scene graph.

``build_edges`` and the label gates in ``_find_match`` were rewritten for
speed without changing their results; these tests pin the new implementations
against the original pairwise / uncached logic.
"""

from __future__ import annotations

import numpy as np

from directme.mapping.scene_graph import (
    EntityNode,
    SceneGraph,
    _norm_label,
    _semantic_compatible,
)


def _reference_near_edges(graph: SceneGraph, k: int, max_distance_m: float) -> list[dict]:
    """The original O(N^2) pairwise loop, verbatim."""
    edges = []
    nodes = list(graph.nodes.values())
    for src in nodes:
        distances = []
        for dst in nodes:
            if src.node_id == dst.node_id:
                continue
            d = float(np.linalg.norm(src.p_world - dst.p_world))
            if d <= max_distance_m:
                distances.append((d, dst))
        for d, dst in sorted(distances, key=lambda x: x[0])[:k]:
            edges.append({
                "source": src.node_id,
                "target": dst.node_id,
                "relation": "near",
                "distance_m": round(d, 3),
                "reference_frame": graph.reference_frame,
            })
    return edges


def _graph_with_nodes(positions, labels=None) -> SceneGraph:
    graph = SceneGraph()
    for i, p in enumerate(positions):
        label = labels[i] if labels else f"label_{i % 7}"
        graph.nodes[f"entity_{i + 1:03d}"] = EntityNode(
            node_id=f"entity_{i + 1:03d}",
            semantic_label=label,
            attributes={"_spatial_absolute": {"p_world": [float(v) for v in p]}},
        )
    return graph


def test_build_edges_matches_pairwise_reference_on_random_graph():
    rng = np.random.default_rng(0)
    positions = rng.normal(scale=1.5, size=(90, 3)).tolist() + rng.uniform(-0.2, 0.2, size=(40, 3)).tolist()
    graph = _graph_with_nodes(positions)
    reference = _reference_near_edges(graph, k=5, max_distance_m=2.0)

    graph.build_edges(k=5, max_distance_m=2.0)
    near = [e for e in graph.edges if e["relation"] == "near"]
    assert near == reference
    assert len(near) > 0


def test_build_edges_keeps_node_order_on_distance_ties():
    # entity_001 sits at the origin with four neighbours at exactly 1 m.
    positions = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (5, 5, 5)]
    graph = _graph_with_nodes(positions)
    reference = _reference_near_edges(graph, k=2, max_distance_m=1.0)

    graph.build_edges(k=2, max_distance_m=1.0)
    near = [e for e in graph.edges if e["relation"] == "near"]
    assert near == reference
    tied = [e["target"] for e in near if e["source"] == "entity_001"]
    assert tied == ["entity_002", "entity_003"]  # first two in node order, like the reference


def test_build_edges_respects_max_distance_and_self_exclusion():
    graph = _graph_with_nodes([(0, 0, 0), (0.5, 0, 0), (3, 0, 0), (2.0, 0, 0)])
    graph.build_edges(k=5, max_distance_m=2.0)
    pairs = {(e["source"], e["target"]) for e in graph.edges}
    assert all(src != tgt for src, tgt in pairs)
    assert ("entity_001", "entity_003") not in pairs  # 3 m away
    assert ("entity_001", "entity_004") in pairs      # exactly at the limit is kept
    assert ("entity_001", "entity_002") in pairs


def test_label_gates_are_unchanged_by_caching():
    assert _norm_label("  Side  Table!! ") == "side table"
    assert _norm_label("  Side  Table!! ") == _norm_label("side table")  # served from the cache
    assert _semantic_compatible("couch", "Couch")
    assert _semantic_compatible("red cup", "cup")
    assert not _semantic_compatible("cup", "Sneakers")
    assert _semantic_compatible("cup", "Sneakers") is False  # cached result is the same object
    assert _semantic_compatible("", "anything") and _semantic_compatible("anything", "")


def test_association_uses_cached_gates_consistently():
    graph = SceneGraph()
    a, _ = graph.upsert_object("Coffee Table", p_world=(0.0, 0.0, 3.0), timestamp=0.0, frame_index=0)
    b, action = graph.upsert_object("table", p_world=(0.1, 0.0, 3.0), timestamp=1.0, frame_index=1)
    assert action == "merge" and a is b
    c, action = graph.upsert_object("Chair", p_world=(0.1, 0.0, 3.0), timestamp=2.0, frame_index=2)
    assert action == "spawn" and c is not a
