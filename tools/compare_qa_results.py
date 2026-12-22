#!/usr/bin/env python3
"""Paired comparison of two UCS-Bench evaluation outputs on the questions they share.

    python tools/compare_qa_results.py --a "results/final_s*.json" --name_a DA3 \\
        --b results/scal3r.json --name_b SCAL3R --out results/compare

Both files are outputs of ``directme/eval/eval_ucsbench.py`` (``--a`` may be a
glob over shards). Questions are joined on ``qid``; every question in the
intersection is answered by both runs, so the difference is paired (McNemar's
test, exact binomial on the questions only one of the two runs got right).

Besides overall, category and subcategory, the comparison is sliced by qtype
(COUNT / BINARY / OTHER, when the rows carry it) and by what the depth + pose
stitched chunks / blocks), and, with ``--frames_root``, by the share of frames
that have a pose in each graph.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict
from math import comb
from pathlib import Path


def mcnemar_p(a_only: int, b_only: int) -> float:
    """Two-sided exact binomial test on the discordant questions."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    p = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def load_details(pattern: str) -> dict:
    rows = {}
    files = sorted(glob.glob(pattern)) if any(ch in pattern for ch in "*?[") else [pattern]
    if not files:
        raise SystemExit(f"no result files match {pattern}")
    for f in files:
        for r in json.loads(Path(f).read_text(encoding="utf-8"))["details"]:
            rows[str(r["qid"])] = r
    return rows


def stratum(uid: str) -> str:
    if uid.startswith("egolife"):
        return "egolife"
    if uid.startswith("scene"):
        return "scene"
    if re.match(r"^[0-9a-f]{8}-", uid):
        return "uuid"
    if re.match(r"^\d+$", uid):
        return "numeric"
    return "named"


def length_class(n_frames: int) -> str:
    return "<300 frames (one DA3 chunk)" if n_frames < 300 else "300-999 frames" if n_frames < 1000 else ">=1000 frames"


def graph_pose_frames(graph_root: str, uid: str) -> int | None:
    p = Path(graph_root) / uid / "directme_mapping_run" / "scene_graph.json"
    if not p.exists():
        p = Path(graph_root) / uid / "scene_graph.json"
    if not p.exists():
        return None
    return len(json.loads(p.read_text(encoding="utf-8"))["metadata"].get("ego_pose_timeline", []))


def table(title: str, groups: dict, name_a: str, name_b: str, order: list | None = None) -> list[str]:
    keys = order or sorted(groups)
    lines = [f"### {title}", "", f"| slice | n | {name_a} | {name_b} | Δ ({name_b} − {name_a}) | {name_a} only / {name_b} only | McNemar p |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    tot = defaultdict(int)
    for k in keys:
        rows = groups[k]
        if not rows:
            continue
        n = len(rows)
        ca = sum(bool(r["a"]) for r in rows)
        cb = sum(bool(r["b"]) for r in rows)
        ao = sum(r["a"] and not r["b"] for r in rows)
        bo = sum(r["b"] and not r["a"] for r in rows)
        tot["n"] += n
        tot["ca"] += ca
        tot["cb"] += cb
        tot["ao"] += ao
        tot["bo"] += bo
        lines.append(f"| {k} | {n} | {100 * ca / n:.2f}% | {100 * cb / n:.2f}% | {100 * (cb - ca) / n:+.2f}pp | {ao} / {bo} | {mcnemar_p(ao, bo):.3g} |")
    if len(keys) > 1 and tot["n"]:
        n, ca, cb = tot["n"], tot["ca"], tot["cb"]
        lines.append(f"| **all** | {n} | **{100 * ca / n:.2f}%** | **{100 * cb / n:.2f}%** | **{100 * (cb - ca) / n:+.2f}pp** | "
                     f"{tot['ao']} / {tot['bo']} | {mcnemar_p(tot['ao'], tot['bo']):.3g} |")
    return lines + [""]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True, help="result JSON of run A (glob allowed)")
    p.add_argument("--b", required=True, help="result JSON of run B (glob allowed)")
    p.add_argument("--name_a", default="A")
    p.add_argument("--name_b", default="B")
    p.add_argument("--frames_root", default="", help="with this, questions are also sliced by pose coverage")
    p.add_argument("--graph_root_a", default="")
    p.add_argument("--graph_root_b", default="")
    p.add_argument("--out", required=True, help="output prefix; writes <out>.md and <out>.json")
    args = p.parse_args()

    a, b = load_details(args.a), load_details(args.b)
    shared = sorted(set(a) & set(b))
    only_a, only_b = len(set(a) - set(b)), len(set(b) - set(a))
    rows = [{"qid": q, "uid": str(a[q]["video_uid"]), "cat": a[q]["category"], "sub": a[q]["subcategory"],
            "qtype": a[q].get("qtype"),
            "a": bool(a[q]["is_correct"]), "b": bool(b[q]["is_correct"]),
             "a_graph_kf": a[q].get("num_graph_keyframes", 0), "b_graph_kf": b[q].get("num_graph_keyframes", 0),
             "a_matched": a[q].get("matched_count"), "b_matched": b[q].get("matched_count")} for q in shared]

    n_frames, cov_a, cov_b = {}, {}, {}
    if args.frames_root:
        for r in rows:
            u = r["uid"]
            if u not in n_frames:
                n_frames[u] = len(list((Path(args.frames_root) / u).glob("*.png")))
            if u not in cov_a:
                cov_a[u] = graph_pose_frames(args.graph_root_a, u) if args.graph_root_a else None
                cov_b[u] = graph_pose_frames(args.graph_root_b, u) if args.graph_root_b else None
    for r in rows:
        r["stratum"] = stratum(r["uid"])
        r["length"] = length_class(n_frames[r["uid"]]) if n_frames else None
        ca = cov_a.get(r["uid"]) / max(n_frames.get(r["uid"], 1), 1) if n_frames and cov_a.get(r["uid"]) is not None else None
        cb = cov_b.get(r["uid"]) / max(n_frames.get(r["uid"], 1), 1) if n_frames and cov_b.get(r["uid"]) is not None else None
        r["coverage"] = None if ca is None else "A covered <80% of frames" if ca < 0.8 else "A covered >=80% of frames"
        r["coverage_gain"] = None if ca is None or cb is None else (
            "B has more pose frames" if cb > ca + 1 else "B has fewer pose frames" if cb < ca - 1 else "same pose frames")

    def by(key):
        g = defaultdict(list)
        for r in rows:
            if r.get(key) is not None:
                g[r[key]].append(r)
        return g

    na, nb = len(a), len(b)
    lines = [f"# {args.name_b} vs {args.name_a}, paired on shared questions", "",
             f"{args.name_a}: {na} answered; {args.name_b}: {nb} answered; shared: **{len(rows)}** "
             f"(only in {args.name_a}: {only_a}, only in {args.name_b}: {only_b}).", ""]
    lines += table("Overall", {"all": rows}, args.name_a, args.name_b)
    lines += table("By category", by("cat"), args.name_a, args.name_b)
    lines += table("By subcategory", by("sub"), args.name_a, args.name_b)
    if any(r.get("qtype") for r in rows):
        lines += table("By qtype", by("qtype"), args.name_a, args.name_b)
    lines += table("By video set", by("stratum"), args.name_a, args.name_b)
    if n_frames:
        order = ["<300 frames (one DA3 chunk)", "300-999 frames", ">=1000 frames"]
        lines += table("By video length", by("length"), args.name_a, args.name_b, order)
    if any(r.get("coverage") for r in rows):
        lines += table(f"By how much of the video {args.name_a} graphs have a pose for", by("coverage"), args.name_a, args.name_b,
                       ["A covered <80% of frames", "A covered >=80% of frames"])
        lines += table(f"Pose coverage, {args.name_b} against {args.name_a}", by("coverage_gain"), args.name_a, args.name_b,
                       ["B has more pose frames", "same pose frames", "B has fewer pose frames"])
    ka = sum(r["a_graph_kf"] for r in rows) / max(len(rows), 1)
    kb = sum(r["b_graph_kf"] for r in rows) / max(len(rows), 1)
    ma = sum(r["a_matched"] or 0 for r in rows) / max(len(rows), 1)
    mb = sum(r["b_matched"] or 0 for r in rows) / max(len(rows), 1)
    lines += [f"Retrieval on the shared questions: graph keyframes per question {args.name_a} {ka:.1f} vs {args.name_b} {kb:.1f}; "
              f"matched nodes per question {args.name_a} {ma:.1f} vs {args.name_b} {mb:.1f}.", ""]

    per_video = defaultdict(list)
    for r in rows:
        per_video[r["uid"]].append(r)
    lines += ["### Per video", "", "| video | set | frames | n | " + args.name_a + " | " + args.name_b + " | Δ |", "|---|---|---:|---:|---:|---:|---:|"]
    for u in sorted(per_video, key=lambda u: (n_frames.get(u, 0), u)):
        rs = per_video[u]
        ca = sum(r["a"] for r in rs)
        cb = sum(r["b"] for r in rs)
        lines.append(f"| {u} | {stratum(u)} | {n_frames.get(u, '-')} | {len(rs)} | {100 * ca / len(rs):.0f}% | {100 * cb / len(rs):.0f}% | "
                     f"{100 * (cb - ca) / len(rs):+.0f}pp |")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[write] {out.with_suffix('.md')}  {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
