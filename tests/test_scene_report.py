"""Tests for the scene-graph report: geometry consistency check and HTML rendering."""

from __future__ import annotations

import numpy as np
import pytest

from directme.geometry.unprojection import backproject_pixel
from directme.viz.scene_report import (
    embed_images,
    render_html,
    run_checks,
    summarize_graph,
)

IMAGE_SIZE = (1920.0, 1080.0)


def _graph_from_boxes(K, n=40):
    """Synthetic graph whose ``p_cam`` is the exact unprojection of its boxes under ``K``."""
    rng = np.random.default_rng(0)
    w, h = IMAGE_SIZE
    nodes = []
    for i in range(n):
        if i == 0:  # one box touching the bottom-right corner pins the image size
            x1, y1, x2, y2 = 1700.0, 900.0, w, h
        else:
            x1, y1 = rng.uniform(0, w * 0.9), rng.uniform(0, h * 0.9)
            x2, y2 = min(w, x1 + rng.uniform(w * 0.03, w * 0.2)), min(h, y1 + rng.uniform(h * 0.03, h * 0.2))
        z = float(rng.uniform(0.5, 5.0))
        p_cam = backproject_pixel((x1 + x2) / 2, (y1 + y2) / 2, z, K)
        nodes.append({
            "node_id": f"entity_{i + 1:03d}",
            "semantic_label": "Cup",
            "aliases": [],
            "place_id": None,
            "attributes": {"color": "red"},
            "spatial_absolute": {
                "reference_frame": "Frame_0_World_Origin",
                "p_world": p_cam.tolist(),
                "observation_count": 1,
                "last_seen_timestamp": float(i),
            },
            "observations": [{
                "timestamp": float(i), "frame_index": i, "track_id": f"track_{i:06d}",
                "p_world": p_cam.tolist(), "p_cam": p_cam.tolist(),
                "confidence": 0.9, "pose_confidence": 1.0, "keyframe_path": None,
                "bbox_xyxy": [x1, y1, x2, y2], "bbox_area": (x2 - x1) * (y2 - y1),
            }],
            "keyframes": [],
            "track_ids": [f"track_{i:06d}"],
            "created_at": float(i), "updated_at": float(i),
        })
    return {
        "schema_version": "directme.scene_graph.v2",
        "reference_frame": "Frame_0_World_Origin",
        "metadata": {},
        "place_nodes": {},
        "nodes": nodes,
        "edges": [],
        "settings": {"merge_threshold_m": 0.5},
    }


def _check(checks, key):
    return next(c for c in checks if c["id"] == key)


def test_bearing_check_passes_for_consistent_intrinsics():
    K = np.array([[1200.0, 0, 960.0], [0, 1200.0, 540.0], [0, 0, 1]])
    s = summarize_graph(_graph_from_boxes(K))
    bearing = _check(run_checks(s), "bearing")
    assert bearing["status"] == "ok"
    assert abs(s.metrics["implied_cx_pct"] - 50.0) < 1.0
    assert s.metrics["viol_lr_pct"] < 2.0


def test_bearing_check_flags_low_resolution_intrinsics():
    # Detection boxes in full-resolution pixels, intrinsics from a 518x378 backend.
    K = np.array([[455.0, 0, 259.0], [0, 455.0, 189.0], [0, 0, 1]])
    s = summarize_graph(_graph_from_boxes(K))
    bearing = _check(run_checks(s), "bearing")
    assert bearing["status"] == "fail"
    assert abs(s.metrics["implied_cx_pct"] - 259.0 / 1920.0 * 100) < 1.0
    assert s.metrics["viol_lr_pct"] > 20.0


def test_report_resolves_keyframes_and_embeds_crops(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    root = tmp_path / "frames"
    (root / "01042").mkdir(parents=True)
    Image.new("RGB", (1920, 1080), (90, 120, 160)).save(root / "01042" / "frame_000000.png")

    K = np.array([[1200.0, 0, 960.0], [0, 1200.0, 540.0], [0, 0, 1]])
    graph = _graph_from_boxes(K, n=3)
    for node in graph["nodes"]:
        node["observations"][0]["keyframe_path"] = "01042/frame_000000.png"
        node["keyframes"] = ["01042/frame_000000.png"]

    s = summarize_graph(graph, scene_id="01042", frames_root=root)
    assert s.meta["n_frames"] == 1
    assert s.meta["n_frames_missing"] == 0
    assert _check(s.checks, "keyframes")["status"] == "ok"

    embed_images(s)
    assert s.meta["has_images"]
    assert s.frames[0]["ctx"].startswith("data:image/jpeg;base64,")
    assert all(row[15] for node in s.nodes for row in node["obs"])

    page = render_html(s)
    assert '"scene_id":"01042"' in page
    assert 'data:image/jpeg;base64,' in page
    assert "__DATA_JSON__" not in page


def test_fragmentation_pairs_use_label_merge_threshold():
    # Two "Cup" nodes 0.2 m apart (threshold 0.35 m) and one 5 m away.
    def node(idx, p):
        return {
            "node_id": f"entity_{idx:03d}", "semantic_label": "Cup", "aliases": [], "place_id": None,
            "attributes": {}, "keyframes": [], "track_ids": [], "created_at": 0.0, "updated_at": 0.0,
            "spatial_absolute": {"p_world": list(p), "observation_count": 1, "last_seen_timestamp": 0.0},
            "observations": [{"timestamp": 0.0, "frame_index": idx, "track_id": f"t{idx}", "p_world": list(p),
                              "confidence": 1.0, "pose_confidence": 1.0, "keyframe_path": None, "bbox_area": 0.0}],
        }
    graph = {
        "schema_version": "directme.scene_graph.v2", "reference_frame": "Frame_0_World_Origin", "metadata": {},
        "place_nodes": {}, "edges": [], "settings": {"merge_threshold_m": 0.5},
        "nodes": [node(1, (0, 0, 0)), node(2, (0.2, 0, 0)), node(3, (5, 0, 0))],
    }
    s = summarize_graph(graph)
    frag = _check(run_checks(s), "fragmentation")
    assert frag["status"] == "warn"
    assert "1 same-label pairs" in frag["summary"]
    assert [item["nodes"] for item in frag["items"]] == [[0, 1]]
