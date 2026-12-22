#!/usr/bin/env python3
"""Export a fully offline HTML debug report for wrong UCS-Bench questions.

The live workbench (``directme.demo.debug_server``) needs a stable connection
to the GPU server. This tool produces one self-contained ``.html`` file —
evaluation summary, per-question evidence, prompts, keyframes and a rendered
top-down scene-graph view — with every image embedded as base64, so it can be
opened from a USB stick / emailed / viewed with no network at all.

The per-question evidence comes from the same ``prepare_question_evidence`` the
evaluator uses, so what you see matches the live workbench and the eval run.

Example
-------
    PYTHONPATH=. python -m directme.demo.export_debug_report \\
        --eval ucsbench_output/align50/exp0_v06_g0.json \\
        --keyword behind --max-questions 20 \\
        --out tmp/debug_report_behind.html
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from directme.demo.debug_server import (
    DEFAULT_FRAMES_ROOT,
    DEFAULT_GRAPH_ROOT,
    _ensure_workbench_frames,
    _raw_qa_item,
    _resolve_graph,
)
from directme.eval.eval_ucsbench import (
    load_graph,
    prepare_question_evidence,
    strip_mcq_uid,
)


REPO_ROOT = Path(__file__).resolve().parents[2]

OPTION_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "at", "is", "are", "it", "its",
    "your", "you", "there", "that", "this", "not", "no", "yes", "and", "or",
    "near", "next", "by", "from", "with", "for", "was", "be",
}


def _b64_image(path: str | Path, max_size: int = 256, quality: int = 60) -> str | None:
    """A base64 JPEG data-URI of ``path``, downscaled to fit ``max_size``."""
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((max_size, max_size))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality)
    except Exception:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _b64_png(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _option_tokens(text: str) -> list[str]:
    tokens = set()
    for token in "".join(c if c.isalnum() or c == "-" else " " for c in str(text).lower()).split():
        if len(token) >= 3 and token not in OPTION_STOPWORDS:
            tokens.add(token)
    return sorted(tokens)


def _item_text(item: dict[str, Any]) -> str:
    return " ".join(str(item.get(k) or "").lower() for k in ("label", "color", "relation", "natural_language"))


def _render_topdown(graph_path: Path, timestamp: float | None) -> str | None:
    from directme.mapping.scene_graph import SceneGraph
    from directme.retrieval.pose_lookup import pose_from_graph_timeline
    from directme.viz.topdown import render_topdown_map

    try:
        graph = SceneGraph.load_json(graph_path)
        pose = pose_from_graph_timeline(graph, timestamp=timestamp) if timestamp is not None else None
        fig, _ax = render_topdown_map(graph, current_pose=pose, figsize=(7.0, 7.0))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        return _b64_png(buf.getvalue())
    except Exception:
        return None
    finally:
        try:
            import matplotlib.pyplot as plt

            plt.close("all")
        except Exception:
            pass


def _question_html(index: int, detail: dict[str, Any], evidence: dict[str, Any], args: argparse.Namespace) -> str:
    esc = html.escape
    items = evidence.get("spatial_items", [])
    gold = str(detail.get("options", {}).get(detail.get("answer_label"), ""))
    tokens = _option_tokens(gold)
    missed = [t for t in tokens if not any(t in _item_text(i) for i in items)]
    relation_counts: dict[str, int] = {}
    for item in items:
        rel = str(item.get("relation") or "unknown")
        relation_counts[rel] = relation_counts.get(rel, 0) + 1

    rows = []
    for item in items:
        hit = any(t in _item_text(item) for t in tokens)
        rows.append(
            f"<tr class=\"{'gold-hit' if hit else ''}\">"
            f"<td>{esc(item.get('node_id'))}</td><td>{esc(item.get('label'))}</td>"
            f"<td>{esc(item.get('color') or '')}</td>"
            f"<td class=\"match-{esc(item.get('match_type') or 'matched')}\">{esc(item.get('match_type') or 'matched')}</td>"
            f"<td>{float(item.get('distance_m') or 0):.2f}</td><td>{esc(item.get('relation') or '')}</td>"
            f"<td>{'yes' if item.get('reachable') else 'no'}</td>"
            f"<td>{len(item.get('keyframes') or [])}</td></tr>"
        )

    options_html = []
    for letter in sorted(detail.get("options", {})):
        text = str(detail["options"][letter])
        letter_tokens = _option_tokens(text)
        chips = " ".join(
            f"<span class=\"tok {'hit' if any(t in _item_text(i) for i in items) else 'miss'}\">{esc(t)}</span>"
            for t in letter_tokens
        )
        classes = ["option"]
        if letter == detail.get("answer_label"):
            classes.append("gold")
        if not detail.get("is_correct") and letter == detail.get("predicted_label"):
            classes.append("pred")
        options_html.append(
            f"<div class=\"{' '.join(classes)}\"><b>{esc(letter)}</b> {esc(text)}"
            f"<span class=\"badges\">{'<span class=tag-right>gold</span>' if letter == detail.get('answer_label') else ''}"
            f"{'<span class=tag-wrong>predicted</span>' if not detail.get('is_correct') and letter == detail.get('predicted_label') else ''}</span>"
            f"<div class=\"toks\">{chips or '<span class=muted>no retrievable tokens</span>'}</div></div>"
        )

    frames_html = []
    for path in evidence.get("frame_paths", []):
        data_uri = _b64_image(path, max_size=args.frame_size, quality=args.quality)
        if data_uri:
            name = Path(str(path)).name
            frames_html.append(f"<figure><img src=\"{data_uri}\" loading=\"lazy\" /><figcaption>{esc(name)}</figcaption></figure>")

    topdown = _render_topdown(Path(evidence["graph_path"]), evidence.get("timestamp_s"))

    return f"""
<section class="question" id="q{index}">
  <h2>#{index} {esc(detail.get('qid'))} <span class="{'right' if detail.get('is_correct') else 'wrong'}">{'correct' if detail.get('is_correct') else 'wrong'}</span></h2>
  <p class="q">{esc(detail.get('question'))}</p>
  <p class="meta">{esc(detail.get('category') or '')} / {esc(detail.get('subcategory') or '')} · t={evidence.get('timestamp_s')}s · predicted <b>{esc(detail.get('predicted_label'))}</b> / gold <b>{esc(detail.get('answer_label'))}</b> · zero-retrieval={'yes' if evidence.get('zero_retrieval') else 'no'}</p>
  <p class="meta">graph: <code>{esc(evidence.get('graph_path'))}</code></p>
  <div class="grid">
    <div>
      <h3>Option evidence coverage</h3>
      <p class="muted">gold tokens: {esc(', '.join(tokens))}{(' · missed: ' + esc(', '.join(missed))) if missed else ''}</p>
      {''.join(options_html)}
      <h3>Retrieved spatial items ({len(items)})</h3>
      <p class="muted">relations: {esc(' '.join(f'{k}:{v}' for k, v in sorted(relation_counts.items())))}</p>
      <table><thead><tr><th>node</th><th>label</th><th>color</th><th>match</th><th>dist</th><th>relation</th><th>reach</th><th>kfs</th></tr></thead>
      <tbody>{''.join(rows)}</tbody></table>
    </div>
    <div>
      <h3>Top-down scene graph at t_q</h3>
      {f'<img class="topdown" src="{topdown}" />' if topdown else '<p class="muted">top-down render unavailable</p>'}
    </div>
  </div>
  <h3>Keyframes ({len(frames_html)}) <span class="muted">selection_mode={esc(evidence.get('selection_mode') or '')}</span></h3>
  <div class="frames">{''.join(frames_html) or '<p class=muted>no frames</p>'}</div>
  <details><summary>DirectMe prior text</summary><pre>{esc(evidence.get('prior_text') or '')}</pre></details>
  <details><summary>Full VLM prompt</summary><pre>{esc(evidence.get('prompt') or '')}</pre></details>
</section>
"""


def build_report(args: argparse.Namespace) -> Path:
    esc = html.escape
    eval_path = Path(args.eval)
    if not eval_path.is_absolute():
        eval_path = (REPO_ROOT / eval_path).resolve()
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    details = data.get("details", [])

    keyword = (args.keyword or "").lower()
    selected = []
    for detail in details:
        if detail.get("is_correct") and not args.include_correct:
            continue
        if keyword:
            option_blob = " ".join(str(v) for v in detail.get("options", {}).values()).lower()
            if keyword not in option_blob and keyword not in str(detail.get("question", "")).lower():
                continue
        if args.qids and str(detail.get("qid")) not in args.qids:
            continue
        selected.append(detail)
    selected = selected[: args.max_questions]
    if not selected:
        raise SystemExit(f"No questions matched (keyword={keyword!r}, qids={args.qids}, max={args.max_questions})")

    sections = []
    toc = []
    for index, detail in enumerate(selected, start=1):
        print(f"[{index}/{len(selected)}] {detail.get('qid')}")
        graph_path = _resolve_graph(detail, data)
        raw = _raw_qa_item(detail, data)
        raw.setdefault("question_timestamps", detail.get("question_timestamps"))
        graph = load_graph(str(graph_path), None)
        evidence = prepare_question_evidence(
            graph, raw,
            top_k=args.top_k,
            reachable_radius_m=args.reachable_radius,
            frames_root=args.frames_root,
            enhanced_retrieval=args.enhanced_retrieval,
            clean_prior=True,
        )
        evidence = _ensure_workbench_frames(evidence, detail.get("video_uid"))
        evidence["graph_path"] = str(graph_path)
        sections.append(_question_html(index, detail, evidence, args))
        toc.append(
            f"<li><a href=\"#q{index}\"><span class=\"{'right' if detail.get('is_correct') else 'wrong'}\">{esc(detail.get('qid'))}</span> — {esc(detail.get('question'))}</a></li>"
        )

    summary = data.get("overall", {})
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>DirectMe Debug Report — {esc(eval_path.name)}{' — ' + esc(keyword) if keyword else ''}</title>
<style>
:root {{ color-scheme: dark; }}
body {{ margin:0; background:#0b0f0d; color:#e8f1ec; font:14px/1.55 Inter,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }}
header {{ padding:18px 22px; border-bottom:1px solid #263932; background:#111815; position:sticky; top:0; }}
h1 {{ margin:0; font-size:17px; }} .muted {{ color:#93a79e; font-size:12px; }}
nav {{ max-width:1180px; margin:0 auto; padding:14px 22px; }}
nav ol {{ margin:6px 0 0; padding-left:20px; }} nav a {{ color:#69d29a; }}
section.question {{ max-width:1180px; margin:0 auto; padding:18px 22px; border-top:1px solid #263932; }}
h2 {{ font-size:16px; }} h3 {{ font-size:13px; color:#cfe3d8; margin:16px 0 6px; }}
span.right {{ color:#74c69d; }} span.wrong {{ color:#ef7d77; }}
p.q {{ font-size:15px; margin:6px 0; }} p.meta, code {{ color:#93a79e; font-size:12px; }}
.grid {{ display:grid; grid-template-columns: minmax(0,1.2fr) minmax(260px,.8fr); gap:18px; }}
@media (max-width:900px) {{ .grid {{ grid-template-columns:1fr; }} }}
table {{ border-collapse:collapse; width:100%; font-size:12px; }}
th,td {{ text-align:left; padding:5px 7px; border-bottom:1px solid #1e2b26; white-space:nowrap; }}
th {{ color:#93a79e; }} tr.gold-hit td {{ background:rgba(105,210,154,.08); }}
.match-matched {{ color:#74c69d; }} .match-fallback {{ color:#e5b75e; }}
.option {{ border:1px solid #263932; border-radius:8px; padding:8px 10px; margin-bottom:8px; font-size:13px; }}
.option.gold {{ border-color:#74c69d; background:rgba(116,198,157,.08); }}
.option.pred {{ border-color:#ef7d77; background:rgba(239,125,119,.07); }}
.badges {{ margin-left:8px; }} .tag-right {{ color:#74c69d; font-size:11px; }} .tag-wrong {{ color:#ef7d77; font-size:11px; }}
.toks {{ margin-top:6px; }} .tok {{ display:inline-block; margin:2px 4px 0 0; padding:2px 6px; border-radius:5px; font:11px/1.5 monospace; }}
.tok.hit {{ border:1px solid #74c69d; color:#74c69d; }} .tok.miss {{ border:1px solid #ef7d77; color:#ef7d77; }}
.frames {{ display:flex; gap:8px; overflow-x:auto; padding-bottom:8px; }}
.frames figure {{ margin:0; flex:0 0 auto; width:150px; }}
.frames img {{ width:150px; height:86px; object-fit:cover; border-radius:6px; border:1px solid #263932; }}
.frames figcaption {{ font:10px monospace; color:#93a79e; margin-top:3px; }}
img.topdown {{ width:100%; border-radius:8px; border:1px solid #263932; }}
details {{ margin:10px 0; }} summary {{ cursor:pointer; color:#cfe3d8; }}
pre {{ white-space:pre-wrap; word-break:break-word; background:#0b110e; border:1px solid #1d2b26; border-radius:8px; padding:12px; font:12px/1.6 monospace; color:#d8e8df; max-height:340px; overflow:auto; }}
</style></head><body>
<header>
  <h1>DirectMe Debug Report — {esc(eval_path.name)}</h1>
  <p class="muted">generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · overall acc {summary.get('acc', 0):.4f} ({summary.get('correct', 0)}/{summary.get('total', 0)}) · {len(selected)} questions{(' · keyword ' + esc(keyword)) if keyword else ''} · offline, all assets embedded</p>
</header>
<nav><p class="muted">Questions</p><ol>{''.join(toc)}</ol></nav>
{''.join(sections)}
</body></html>"""

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"[SAVE] {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", required=True, help="evaluation JSON with details (path relative to repo root is fine)")
    parser.add_argument("--keyword", default="", help="keep questions whose question text or any option text contains this (e.g. behind)")
    parser.add_argument("--qids", nargs="*", default=[], help="explicit qid whitelist")
    parser.add_argument("--include-correct", action="store_true")
    parser.add_argument("--max-questions", type=int, default=20)
    parser.add_argument("--top_k", type=int, default=32)
    parser.add_argument("--reachable_radius", type=float, default=10.0)
    parser.add_argument("--enhanced_retrieval", action="store_true")
    parser.add_argument("--frames_root", default=str(DEFAULT_FRAMES_ROOT))
    parser.add_argument("--graph_root", default=str(DEFAULT_GRAPH_ROOT))
    parser.add_argument("--frame_size", type=int, default=256, help="keyframe thumbnail max edge in px")
    parser.add_argument("--quality", type=int, default=60, help="JPEG quality for embedded keyframes")
    parser.add_argument("--out", default="tmp/directme_debug_report.html")
    args = parser.parse_args()

    from directme.demo.debug_server import configure

    configure(
        eval_root=(REPO_ROOT / "ucsbench_output").resolve(),
        graph_root=Path(args.graph_root).resolve(),
        frames_root=Path(args.frames_root).resolve(),
    )
    build_report(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
