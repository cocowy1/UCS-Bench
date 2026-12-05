"""Lightweight visualization utilities for DirectMe scene graphs.

Heavy dependencies (matplotlib, Pillow) are imported lazily so importing
``directme.viz`` is cheap when no rendering is requested.
"""

from directme.viz.scene_report import (
    embed_images,
    render_html,
    render_overview_png,
    run_checks,
    save_scene_report,
    summarize_graph,
    summarize_graphs_dir,
)
from directme.viz.topdown import render_topdown_map, save_topdown_map

__all__ = [
    "render_topdown_map",
    "save_topdown_map",
    "embed_images",
    "render_html",
    "render_overview_png",
    "run_checks",
    "save_scene_report",
    "summarize_graph",
    "summarize_graphs_dir",
]
