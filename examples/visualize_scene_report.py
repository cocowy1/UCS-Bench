#!/usr/bin/env python3
"""Build an interactive HTML report (plus a PNG overview) for a scene graph.

Single graph — self-contained HTML with keyframe thumbnails:

    python examples/visualize_scene_report.py \\
        --graph release/ucsbench_scene_graphs_v1/01020/scene_graph.json \\
        --frames-root /data/ywang/dataset/SpatialMemory/data_frames_1fps \\
        --out vis_output/01020

    # writes <out>/scene_graph_report.html (open in a browser) and <out>/overview.png

Whole directory — image-free checks for every ``<scene>/scene_graph.json``,
one thumbnail PNG per scene, ``summary.csv`` and ``index.html``:

    python examples/visualize_scene_report.py \\
        --graphs-dir release/ucsbench_scene_graphs_v1 --out vis_output/ucsbench_all

The HTML report has four panels: Map (top-down XZ canvas with the ego
trajectory, FOV wedge, nodes, time scrubbing), Labels (thumbnail gallery per
semantic label), Frames (every keyframe with its detections) and Checks
(automatic sanity checks; click an item to inspect the offending node).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from directme.viz.scene_report import (  # noqa: E402
    check_counts,
    render_overview_png,
    save_scene_report,
    summarize_graph,
    summarize_graphs_dir,
)

DEFAULT_FRAMES_ROOT = "/data/ywang/dataset/SpatialMemory/data_frames_1fps"


def _print_checks(graph_path: Path, frames_root: str | None) -> None:
    """Print the sanity checks as text (useful when logging over many graphs)."""
    import json

    s = summarize_graph(json.loads(graph_path.read_text(encoding="utf-8")), graph_path=graph_path, frames_root=frames_root)
    m = s.meta
    print(
        f"[{m['scene_id']}] nodes={m['n_nodes']} obs={m['n_obs']} singletons={m['singletons']} "
        f"labels={m['n_labels']} places={m['n_places']} poses={m['n_timeline']} path={m['path_m']}m"
    )
    for ch in s.checks:
        print(f"  [{ch['status']:4}] {ch['title']}: {ch['summary']}")
        for line in ch.get("lines", []):
            print(f"         {line}")
    counts = check_counts(s)
    print(f"  => {counts['fail']} failed, {counts['warn']} warnings")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Interactive HTML + PNG report for a DirectMe scene graph.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--graph", help="path to one scene_graph.json")
    p.add_argument("--graphs-dir", help="batch mode: directory of <scene>/scene_graph.json")
    p.add_argument("--frames-root", default=DEFAULT_FRAMES_ROOT,
                   help="root of <uid>/frame_XXXXXX.png keyframes used to resolve stored keyframe paths")
    p.add_argument("--out", help="output directory (default vis_output/<scene> under the repo)")
    p.add_argument("--no-images", action="store_true", help="skip keyframe thumbnails (smaller HTML)")
    p.add_argument("--no-png", action="store_true", help="skip the PNG overview")
    p.add_argument("--context-width", type=int, default=None, help="width of the full-frame thumbnails (0 disables)")
    p.add_argument("--crop-size", type=int, default=None, help="longest side of per-observation crops (0 disables)")
    p.add_argument("--jpeg-quality", type=int, default=75)
    p.add_argument("--print-checks", action="store_true", help="also print the sanity checks to stdout")
    p.add_argument("--workers", type=int, default=4, help="batch mode: parallel processes")
    args = p.parse_args()

    if not args.graph and not args.graphs_dir:
        p.error("give --graph <scene_graph.json> or --graphs-dir <dir>")

    if args.graphs_dir:
        out = Path(args.out) if args.out else _REPO_ROOT / "vis_output" / Path(args.graphs_dir).name
        paths = summarize_graphs_dir(args.graphs_dir, out, frames_root=args.frames_root, workers=args.workers)
        print(f"[index] {paths['index']}")
        print(f"[csv]   {paths['csv']}")
        print(f"[png]   {paths['png_dir']}")
        return

    graph = Path(args.graph)
    scene_dir = graph.parent
    if scene_dir.name == "directme_mapping_run":  # <root>/<uid>/directme_mapping_run/scene_graph.json
        scene_dir = scene_dir.parent
    out = Path(args.out) if args.out else _REPO_ROOT / "vis_output" / scene_dir.name
    written = save_scene_report(
        graph, out,
        frames_root=args.frames_root,
        images=not args.no_images,
        png=not args.no_png,
        context_width=args.context_width,
        crop_size=args.crop_size,
        quality=args.jpeg_quality,
    )
    for kind, path in written.items():
        print(f"[{kind}] {path} ({path.stat().st_size / 1e6:.1f} MB)")
    if args.print_checks:
        _print_checks(graph, args.frames_root)


if __name__ == "__main__":
    main()
