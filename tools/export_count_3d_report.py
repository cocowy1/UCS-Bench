#!/usr/bin/env python3
"""Offline debug report for wrong COUNT questions, with an interactive 3D
scene graph + ego trajectory per question (no 2D top-down).

    PYTHONPATH=. python tools/export_count_3d_report.py \
        --eval 'final_debias_s*.json' --num 2 --out tmp/debug_count_3d.html
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
REPO_ROOT = Path(__file__).resolve().parent.parent

from directme.demo.export_debug_report import _b64_image, _item_text, _option_tokens  # noqa: E402
from directme.demo.export_graph_3d import _load_graph_data  # noqa: E402


def _pick_questions(details: list[dict], num: int) -> list[dict]:
    """Two informative wrong COUNT questions: one with retrieval evidence, one without."""
    wrong = [d for d in details if not d.get("is_correct") and d.get("qtype") == "COUNT"]
    with_ev = [d for d in wrong if d.get("matched_count", 0) >= 3]
    zero = [d for d in wrong if d.get("zero_retrieval")]
    picks = []
    if with_ev:
        picks.append(max(with_ev, key=lambda d: d.get("matched_count", 0)))
    if zero:
        picks.append(max(zero, key=lambda d: d.get("matched_count", 0)))
        if picks[0] is picks[-1]:
            picks = [picks[0]]
    seen = {id(p) for p in picks}
    for d in wrong:
        if len(picks) >= num:
            break
        if id(d) not in seen:
            picks.append(d)
    return picks[:num]


def _evidence_for(detail: dict, data: dict, args) -> tuple[dict, dict]:
    import directme.demo.debug_server as ds

    ds.configure(ds.DEFAULT_EVAL_ROOT.resolve(), ds.DEFAULT_GRAPH_ROOT.resolve(), ds.DEFAULT_FRAMES_ROOT.resolve())
    graph_path = ds._resolve_graph(detail, data)
    raw = ds._raw_qa_item(detail, data)
    if not raw.get("question_timestamps"):
        # eval details carry no timestamp; look the entry up in the QA shards
        uid = str(detail.get("video_uid"))
        for qa_file in Path("ucsbench_output/full2026").glob(f"qa_full_*/{uid}-mcq.json"):
            for entry in json.loads(qa_file.read_text(encoding="utf-8")):
                if str(entry.get("qid")) == str(detail.get("qid")):
                    raw = entry
                    break
            if raw.get("question_timestamps"):
                break
    raw.setdefault("question_timestamps", detail.get("question_timestamps"))
    from directme.eval.eval_ucsbench import load_graph, prepare_question_evidence

    graph = load_graph(str(graph_path), None)
    ev = prepare_question_evidence(
        graph, raw, top_k=args.top_k, reachable_radius_m=args.reachable_radius,
        frames_root=args.frames_root, clean_prior=True,
    )
    ev = ds._ensure_workbench_frames(ev, detail.get("video_uid"))
    ev["graph_path"] = str(graph_path)
    return ev, {"retrieved": [i["node_id"] for i in ev.get("spatial_items", [])], "ts": ev.get("timestamp_s")}


def _option_html(detail: dict, items: list[dict]) -> str:
    esc = html.escape
    out = []
    for letter in sorted(detail.get("options", {})):
        text = str(detail["options"][letter])
        tokens = _option_tokens(text)
        chips = " ".join(
            f"<span class=\"tok {'hit' if any(t in _item_text(i) for i in items) else 'miss'}\">{esc(t)}</span>"
            for t in tokens
        )
        cls = ["option"]
        if letter == detail.get("answer_label"):
            cls.append("gold")
        if not detail.get("is_correct") and letter == detail.get("predicted_label"):
            cls.append("pred")
        badges = ""
        if letter == detail.get("answer_label"):
            badges += "<span class='tag-right'>gold</span>"
        if not detail.get("is_correct") and letter == detail.get("predicted_label"):
            badges += "<span class='tag-wrong'>predicted</span>"
        out.append(f"<div class=\"{' '.join(cls)}\"><b>{esc(letter)}</b> {esc(text)} <span class=\"badges\">{badges}</span><div class=\"toks\">{chips}</div></div>")
    return "".join(out)


_SECTION = """
<section class="question" id="q{index}">
  <h2>#{index} {qid} <span class="wrong">wrong · COUNT</span></h2>
  <p class="q">{question}</p>
  <p class="meta">{cat} / {subcat} · t_q={ts}s · matched={matched} · zero_retrieval={zero} · predicted <b>{pred}</b> / gold <b>{gold}</b></p>
  <p class="meta">graph: <code>{graph}</code></p>
  <div class="cols">
    <div class="col-left">
      <h3>Options &amp; retrieval coverage</h3>
      {options}
      <h3>Retrieved spatial items ({n_items}) <span class="muted">绿色圈 = 这些节点已标记在 3D 图中</span></h3>
      <table><thead><tr><th>node</th><th>label</th><th>match</th><th>dist</th><th>relation</th></tr></thead><tbody>{rows}</tbody></table>
      <h3>Keyframes ({n_frames})</h3>
      <div class="frames">{frames}</div>
      <details><summary>DirectMe prior text</summary><pre>{prior}</pre></details>
      <details><summary>Full VLM prompt</summary><pre>{prompt}</pre></details>
    </div>
    <div class="col-right">
      <h3>3D scene graph + ego trajectory</h3>
      <p class="muted">拖动旋转 · 右键平移 · 滚轮缩放 · 时间轴回放轨迹 · 搜索框过滤标签（例：{search_hint}）</p>
      <div class="viewer" id="viewer{index}" data-index="{index}"></div>
    </div>
  </div>
</section>
"""

_VIEWER_LIB = """
function hexToRgb(h){h=h.replace('#','');return [parseInt(h.slice(0,2),16),parseInt(h.slice(2,4),16),parseInt(h.slice(4,6),16)];}
const PALETTE={'red':'#ec7f73','orange':'#e6a45f','yellow':'#e5cf64','green':'#7fc8a9','blue':'#86afd8','cyan':'#6fd1d4','purple':'#b89ce5','pink':'#e493b5','brown':'#b19072','gray':'#9aa4a0','black':'#3d4541','white':'#e7ece8'};
function createViewer(container, DATA, RETRIEVED, QUERY_LABEL){
  container.innerHTML = `<div class="toolbar">
    <label>搜索 <input class="vsearch" placeholder="label..." size="12"></label>
    <label><input type="checkbox" class="vedges"> near边</label>
    <label><input type="checkbox" class="vlabels" checked> 标签</label>
    <label>时间 <input type="range" class="vtime" min="0" max="1000" value="1000" style="width:130px"> <span class="vclock" style="font:11px monospace"></span></label></div>
    <div class="stage3d"><canvas class="vcanvas"></canvas><div class="vhud"></div><div class="vtip"></div></div>`;
  const canvas=container.querySelector('.vcanvas'), hud=container.querySelector('.vhud'), tip=container.querySelector('.vtip');
  const ctx=canvas.getContext('2d');
  let W=0,H=0;
  function resize(){W=canvas.width=canvas.clientWidth*devicePixelRatio;H=canvas.height=canvas.clientHeight*devicePixelRatio;}
  new ResizeObserver(resize).observe(container.querySelector('.stage3d')); resize();
  const norm=s=>String(s||'').toLowerCase();
  const target={x:0,y:0,z:0}; let yaw=0.6,pitch=0.9,dist=12,time=Infinity;
  (function fit(){let a=1e9,b=-1e9,c=1e9,d=-1e9,e=1e9,f=-1e9;
    for(const n of DATA.nodes){a=Math.min(a,n.x);b=Math.max(b,n.x);c=Math.min(c,n.y);d=Math.max(d,n.y);e=Math.min(e,n.z);f=Math.max(f,n.z);}
    target.x=(a+b)/2;target.y=(c+d)/2;target.z=(e+f)/2;dist=Math.max(3,(b-a+f-e)*0.6);})();
  DATA.maxT=DATA.timeline.length?DATA.timeline[DATA.timeline.length-1].t:1;
  const RET=new Set(RETRIEVED);
  let drag=null,drawn=[];
  canvas.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,btn:e.button};canvas.setPointerCapture(e.pointerId);});
  canvas.addEventListener('pointerup',()=>drag=null);
  canvas.addEventListener('pointermove',e=>{
    if(drag){const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;
      if(drag.btn===2){const s=dist*0.0016,sx=Math.sin(yaw),cx=Math.cos(yaw);target.x+=dx*sx*s;target.z+=-dx*cx*s;target.y+=dy*s;}
      else{yaw+=dx*0.006;pitch=Math.min(1.5,Math.max(0.05,pitch-dy*0.006));}}
    const r=canvas.getBoundingClientRect();const px=e.offsetX*devicePixelRatio,py=e.offsetY*devicePixelRatio;
    let best=null,bd=16*devicePixelRatio;
    for(const p of drawn){const dd=Math.hypot(p.sx-px,p.sy-py);if(dd<bd+p.r&&dd<p.r*3){bd=dd;best=p.n;}}
    if(best){tip.style.display='block';tip.style.left=(e.offsetX+14)+'px';tip.style.top=(e.offsetY+10)+'px';
      tip.innerHTML=`<b>${best.label}</b> (${best.id})<br>pos ${best.x}, ${best.y}, ${best.z} m · obs ${best.obs} · first ${best.t0}s`;}
    else tip.style.display='none';
  });
  canvas.addEventListener('wheel',e=>{e.preventDefault();dist*=Math.exp(e.deltaY*0.001);dist=Math.min(80,Math.max(1,dist));},{passive:false});
  canvas.addEventListener('contextmenu',e=>e.preventDefault());
  container.querySelector('.vtime').addEventListener('input',e=>{time=+e.target.value/1000*DATA.maxT;});
  function eye(){const cx=Math.cos(pitch)*Math.sin(yaw),cy=Math.sin(pitch),cz=Math.cos(pitch)*Math.cos(yaw);
    return {x:target.x+cx*dist,y:target.y+cy*dist,z:target.z+cz*dist};}
  function project(p,eyeP,out){
    let fx=target.x-eyeP.x,fy=target.y-eyeP.y,fz=target.z-eyeP.z;const fl=Math.hypot(fx,fy,fz);fx/=fl;fy/=fl;fz/=fl;
    let rx=fz,rz=-fx;const rl=Math.hypot(rx,rz)||1;rx/=rl;rz/=rl;
    const ux=-rz*fy,uy=rz*fx-rx*fz,uz=rx*fy;
    const dx=p.x-eyeP.x,dy=p.y-eyeP.y,dz=p.z-eyeP.z;
    const z=dx*fx+dy*fy+dz*fz;if(z<0.05)return false;
    const x=dx*rx+dz*rz,y=dx*ux+dy*uy+dz*uz;const f=(H*0.9)/z;
    out.sx=W/2+x*f;out.sy=H/2-y*f;out.depth=z;out.scale=f;return true;}
  function nodeColor(n){return PALETTE[norm(n.color)]||'#8fb8a4';}
  const searchEl=container.querySelector('.vsearch'),edgesEl=container.querySelector('.vedges'),
        labelsEl=container.querySelector('.vlabels'),clockEl=container.querySelector('.vclock');
  function frame(){
    const t=Math.min(time,DATA.maxT);clockEl.textContent='t='+(isFinite(t)?t.toFixed(0):'end')+'s';
    ctx.fillStyle='#0e120f';ctx.fillRect(0,0,W,H);
    const eyeP=eye();const o={};
    ctx.strokeStyle='rgba(96,115,106,.22)';ctx.lineWidth=1;ctx.beginPath();
    for(let i=-5;i<=5;i++){const a={},b={},c={},d={};
      if(project({x:target.x+i,y:0,z:target.z-5},eyeP,a)&&project({x:target.x+i,y:0,z:target.z+5},eyeP,b)){ctx.moveTo(a.sx,a.sy);ctx.lineTo(b.sx,b.sy);}
      if(project({x:target.x-5,y:0,z:target.z+i},eyeP,c)&&project({x:target.x+5,y:0,z:target.z+i},eyeP,d)){ctx.moveTo(c.sx,c.sy);ctx.lineTo(d.sx,d.sy);}}
    ctx.stroke();
    const term=norm(searchEl.value);const showE=edgesEl.checked,showL=labelsEl.checked;
    const matches=n=>!term||norm(n.label).includes(term)||norm(n.label).split(/[^a-z0-9]+/).some(x=>term&&x.startsWith(term));
    const visible=n=>n.t0<=t;
    drawn.length=0;
    if(showE){ctx.strokeStyle='rgba(138,164,154,.15)';ctx.lineWidth=1;ctx.beginPath();
      const byId=new Map(DATA.nodes.map(n=>[n.id,n]));const ea={},eb={};
      for(const [s,tt] of DATA.edges){const a=byId.get(s),b=byId.get(tt);
        if(!a||!b||!visible(a)||!visible(b))continue;
        if(project(a,eyeP,ea)&&project(b,eyeP,eb)){ctx.moveTo(ea.sx,ea.sy);ctx.lineTo(eb.sx,eb.sy);}}
      ctx.stroke();}
    const pts=DATA.timeline.filter(r=>r.t<=t);
    ctx.strokeStyle='#e5b75e';ctx.lineWidth=2;ctx.beginPath();let started=false;const tp={};
    for(const r of pts){if(project({x:r.p[0],y:r.p[1],z:r.p[2]},eyeP,tp)){if(!started){ctx.moveTo(tp.sx,tp.sy);started=true;}else ctx.lineTo(tp.sx,tp.sy);}}
    ctx.stroke();
    const items=DATA.nodes.filter(visible);
    const proj=items.map(n=>{const p={n};if(!project(n,eyeP,p))p.depth=-1;return p;});
    proj.sort((a,b)=>b.depth-a.depth);
    for(const p of proj){
      if(p.depth<0)continue;
      const isRet=RET.has(p.n.id);const matched=matches(p.n);
      let r=Math.max(2.5*devicePixelRatio,Math.min(8*devicePixelRatio,(2+Math.min(p.n.obs,20))*0.5*p.scale*0.035*devicePixelRatio*(dist/12+0.6)));
      if(isRet){ctx.beginPath();ctx.arc(p.sx,p.sy,r+3*devicePixelRatio,0,7);ctx.strokeStyle='#69d29a';ctx.lineWidth=2*devicePixelRatio;ctx.stroke();}
      ctx.beginPath();ctx.arc(p.sx,p.sy,r,0,7);
      ctx.fillStyle=(term&&!matched)?'#3d4541':nodeColor(p.n);ctx.globalAlpha=(term&&!matched)?0.3:1;ctx.fill();ctx.globalAlpha=1;
      if(showL&&matched&&(isRet||term||p.n.obs>=4||DATA.nodes.length<=350)){
        ctx.font=`${11*devicePixelRatio}px sans-serif`;ctx.fillStyle='#dfeee6';ctx.fillText(p.n.label,p.sx+r+2,p.sy-r-2);}
      drawn.push(p);
    }
    hud.textContent=`${DATA.nodes.length} nodes · 显示 ${items.length}${QUERY_LABEL?' · 检索目标: '+QUERY_LABEL:''}`;
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}
"""


def build(args: argparse.Namespace) -> Path:
    esc = html.escape
    base = Path("ucsbench_output/full2026")
    details = []
    for p in sorted(base.glob(args.eval)):
        details.extend(json.loads(p.read_text(encoding="utf-8")).get("details", []))
    picks = _pick_questions(details, args.num)
    if not picks:
        raise SystemExit("no wrong COUNT questions matched")
    print(f"picked {[d['qid'] for d in picks]}")

    sections, viewers = [], []
    for index, detail in enumerate(picks, start=1):
        print(f"[{index}] {detail['qid']}")
        ev, extras = _evidence_for(detail, {"config": {}}, args)
        items = ev.get("spatial_items", [])
        # query target label from intent for the viewer hint
        intent = ev.get("intent", {})
        query_label = ", ".join(intent.get("labels", []) or [])
        graph_data = _load_graph_data(Path(ev["graph_path"]), args.max_edges)

        rows = "".join(
            f"<tr class=\"{'gold-hit' if any(t in _item_text(i) for t in _option_tokens(str(detail['options'].get(detail['answer_label'],'')))) else ''}\">"
            f"<td>{esc(i.get('node_id'))}</td><td>{esc(i.get('label'))}</td>"
            f"<td>{esc(i.get('match_type') or 'matched')}</td>"
            f"<td>{float(i.get('distance_m') or 0):.2f}</td><td>{esc(i.get('relation') or '')}</td></tr>"
            for i in items
        )
        frames = []
        for path in ev.get("frame_paths", []):
            uri = _b64_image(path, max_size=args.frame_size, quality=args.quality)
            if uri:
                frames.append(f"<figure><img src=\"{uri}\" loading=\"lazy\"/><figcaption>{esc(Path(str(path)).name)}</figcaption></figure>")

        sections.append(_SECTION.format(
            index=index, qid=esc(detail["qid"]), question=esc(detail["question"]),
            cat=esc(detail.get("category") or ""), subcat=esc(detail.get("subcategory") or ""),
            ts=ev.get("timestamp_s"), matched=ev.get("matched_count"),
            zero='yes' if ev.get("zero_retrieval") else 'no',
            pred=esc(detail.get("predicted_label")), gold=esc(detail.get("answer_label")),
            graph=esc(ev["graph_path"]), options=_option_html(detail, items),
            n_items=len(items), rows=rows, n_frames=len(frames), frames="".join(frames) or "<p class=muted>no frames</p>",
            prior=esc(ev.get("prior_text") or ""), prompt=esc(ev.get("prompt") or ""),
            search_hint=esc(query_label or "cup, plate..."),
        ))

        import directme.demo.debug_server as ds
        ds.configure(ds.DEFAULT_EVAL_ROOT.resolve(), ds.DEFAULT_GRAPH_ROOT.resolve(), ds.DEFAULT_FRAMES_ROOT.resolve())
        raw = ds._raw_qa_item(detail, {"config": {}})
        stop = {"the", "a", "an", "of", "to", "in", "on", "at", "is", "are", "your", "you", "how", "many", "times", "did", "do", "there"}
        opts = {k: str(v) for k, v in (detail.get("options") or {}).items()}
        opt_tokens = {L: sorted({w for w in txt.lower().replace("-", " ").split() if len(w) >= 3 and w not in stop}) for L, txt in opts.items()}
        node_opt = {}
        for node in graph_data["nodes"]:
            words = {w for w in str(node["label"]).lower().replace("/", " ").split() if len(w) >= 3}
            for L, toks in opt_tokens.items():
                if words and any(any(w == t or (w in t and abs(len(w) - len(t)) <= 2) for t in toks) for w in words):
                    node_opt[node["id"]] = L
                    break
        graph_data["nodeOpt"] = node_opt
        viewers.append(
            f"createViewer(document.getElementById('viewer{index}'), "
            f"{json.dumps(graph_data, ensure_ascii=False)}, "
            f"{json.dumps(extras['retrieved'])}, {json.dumps(query_label)});"
        )

    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>DirectMe COUNT Debug — 3D</title><style>
:root{{color-scheme:dark}}
body{{margin:0;background:#0b0f0d;color:#e8f1ec;font:14px/1.55 Inter,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}}
header{{padding:16px 22px;border-bottom:1px solid #263932;background:#111815}}
h1{{margin:0;font-size:16px}} .muted{{color:#93a79e;font-size:12px}}
section.question{{max-width:1500px;margin:0 auto;padding:18px 22px;border-top:1px solid #263932}}
h2{{font-size:16px}}h3{{font-size:13px;color:#cfe3d8;margin:14px 0 6px}}
span.wrong{{color:#ef7f77}}p.q{{font-size:15px;margin:6px 0}}p.meta,.muted{{color:#93a79e;font-size:12px}}
.cols{{display:grid;grid-template-columns:minmax(0,1fr) minmax(430px,640px);gap:18px}}
@media(max-width:1100px){{.cols{{grid-template-columns:1fr}}}}
table{{border-collapse:collapse;width:100%;font-size:12px}}
th,td{{text-align:left;padding:5px 7px;border-bottom:1px solid #1e2b26;white-space:nowrap}}
th{{color:#93a79e}}tr.gold-hit td{{background:rgba(105,210,154,.08)}}
.match-matched{{color:#74c69d}}.match-fallback{{color:#e5b75e}}
.option{{border:1px solid #263932;border-radius:8px;padding:8px 10px;margin-bottom:8px;font-size:13px}}
.option.gold{{border-color:#74c69d;background:rgba(116,198,157,.08)}}
.option.pred{{border-color:#ef7d77;background:rgba(239,125,119,.07)}}
.tag-right{{color:#74c69d;font-size:11px}}.tag-wrong{{color:#ef7d77;font-size:11px}}
.toks{{margin-top:5px}}.tok{{display:inline-block;margin:2px 4px 0 0;padding:2px 6px;border-radius:5px;font:11px monospace}}
.tok.hit{{border:1px solid #74c69d;color:#74c69d}}.tok.miss{{border:1px solid #ef7d77;color:#ef7d77}}
.frames{{display:flex;gap:8px;overflow-x:auto;padding-bottom:8px}}
.frames figure{{margin:0;flex:0 0 auto;width:140px}}
.frames img{{width:140px;height:80px;object-fit:cover;border-radius:6px;border:1px solid #263932}}
.frames figcaption{{font:10px monospace;color:#93a79e;margin-top:3px}}
details{{margin:8px 0}}summary{{cursor:pointer;color:#cfe3d8}}
pre{{white-space:pre-wrap;word-break:break-word;background:#0b110e;border:1px solid #1d2b26;border-radius:8px;padding:12px;font:12px/1.6 monospace;color:#d8e8df;max-height:300px;overflow:auto}}
.viewer{{border:1px solid #263932;border-radius:10px;background:#0e120f;overflow:hidden}}
.toolbar{{display:flex;gap:10px;align-items:center;padding:8px 10px;border-bottom:1px solid #263932;flex-wrap:wrap}}
.toolbar label{{color:#93a79e;font-size:11px;display:flex;gap:4px;align-items:center}}
.toolbar input{{background:#0d1512;color:inherit;border:1px solid #263932;border-radius:5px;padding:3px 6px}}
input[type=range]{{accent-color:#69d29a}}
.stage3d{{position:relative;height:520px}}
.vcanvas{{width:100%;height:100%;display:block;cursor:grab}}
.vhud{{position:absolute;top:6px;left:8px;font:10px monospace;color:#93a79e;pointer-events:none}}
.vtip{{position:absolute;pointer-events:none;background:rgba(10,16,13,.92);border:1px solid #355248;border-radius:6px;padding:5px 8px;font-size:11px;display:none;z-index:5}}
</style></head><body>
<header><h1>DirectMe COUNT Debug — wrong COUNT questions with 3D scene graph</h1>
<p class="muted">source {esc(args.eval)} · {len(picks)} questions · all assets embedded, offline</p></header>
{''.join(sections)}
<script>{_VIEWER_LIB}
{chr(10).join(viewers)}
</script></body></html>"""

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"[SAVE] {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", default="final_debias_s*.json")
    parser.add_argument("--num", type=int, default=2)
    parser.add_argument("--top_k", type=int, default=32)
    parser.add_argument("--reachable_radius", type=float, default=10.0)
    parser.add_argument("--frames_root", default="data/UCS-Bench/data_frames_1fps")
    parser.add_argument("--frame_size", type=int, default=240)
    parser.add_argument("--quality", type=int, default=60)
    parser.add_argument("--max_edges", type=int, default=12000)
    parser.add_argument("--out", default="tmp/debug_count_3d.html")
    args = parser.parse_args()
    build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
