#!/usr/bin/env python3
"""Export one scene graph as a fully offline, interactive 3D viewer HTML.

The live workbench renders 3D with three.js from a CDN and the offline report
only embeds a flat top-down image — both fail when the network is down or the
graph is too dense to read in 2D. This tool embeds the graph data plus a small
dependency-free canvas 3D renderer (painter's algorithm, orbit controls) into
a single HTML file that opens anywhere.

Highlights
----------
* retrieved node ids from an eval ``--eval/--qid`` pair (green)
* nodes whose label matches ``--highlight-label`` (orange)
* option tokens of the gold/predicted answers, matched against labels (cyan)

Example
-------
    PYTHONPATH=. python -m directme.demo.export_graph_3d \\
        --graph /data/.../2c0c6508.../directme_mapping_run/scene_graph.json \\
        --eval ucsbench_output/align50/exp0_v06_g0.json \\
        --qid 2c0c6508-397f-4c48-aeb7-abc7a3cae8d1_3_T1 \\
        --out tmp/graph_3d_2c0c6508_3_T1.html
"""

from __future__ import annotations

import argparse
import base64
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_graph_data(graph_path: Path, max_edges: int) -> dict[str, Any]:
    data = json.loads(graph_path.read_text(encoding="utf-8"))
    nodes = []
    for node in data.get("nodes", []):
        p = node.get("spatial_absolute", {}).get("p_world") or node.get("p_world") or [0, 0, 0]
        nodes.append({
            "id": node.get("node_id"),
            "label": node.get("semantic_label"),
            "color": str(node.get("attributes", {}).get("color") or ""),
            "x": round(float(p[0]), 3),
            "y": round(float(p[1]), 3),
            "z": round(float(p[2]), 3),
            "obs": len(node.get("observations") or []),
            "t0": round(float(node.get("first_seen_timestamp") or 0), 1),
        })
    places = [
        {"id": pid, "label": place.get("label", pid), "x": round(float(place["centroid"][0]), 3),
         "y": round(float(place["centroid"][1]), 3), "z": round(float(place["centroid"][2]), 3),
         "members": len(place.get("member_node_ids") or [])}
        for pid, place in (data.get("place_nodes") or {}).items()
    ]
    edges = [
        [e.get("source"), e.get("target"), round(float(e.get("distance_m") or 0), 2)]
        for e in data.get("edges", []) if e.get("relation") == "near"
    ][:max_edges]
    timeline = [
        {"t": round(float(rec.get("timestamp") or 0), 1),
         "p": [round(float(v), 3) for v in (rec.get("translation") or [0, 0, 0])]}
        for rec in (data.get("metadata") or {}).get("ego_pose_timeline", [])
        if rec.get("translation")
    ]
    return {"nodes": nodes, "places": places, "edges": edges, "timeline": timeline}


def _retrieved_ids(eval_path: Path, qid: str, graph_path: Path) -> tuple[list[str], float, dict[str, str]]:
    """Retrieved node ids, question timestamp, and option letter -> text."""
    import sys

    sys.path.insert(0, str(REPO_ROOT))
    from directme.demo.debug_server import _raw_qa_item, _resolve_graph  # noqa: E402
    from directme.eval.eval_ucsbench import load_graph, prepare_question_evidence  # noqa: E402

    data = json.loads(eval_path.read_text(encoding="utf-8"))
    detail = next((d for d in data.get("details", []) if str(d.get("qid")) == qid), None)
    if detail is None:
        raise SystemExit(f"qid {qid} not found in {eval_path}")
    resolved = _resolve_graph(detail, data)
    if resolved != graph_path.resolve():
        print(f"[warn] eval records a different graph: {resolved}")
    raw = _raw_qa_item(detail, data)
    raw.setdefault("question_timestamps", detail.get("question_timestamps"))
    evidence = prepare_question_evidence(
        load_graph(str(resolved), None), raw,
        top_k=32, reachable_radius_m=10.0,
        frames_root=str(REPO_ROOT / "tmp"),  # unused: no keyframes needed here
        clean_prior=True,
    )
    options = {k: str(v) for k, v in (detail.get("options") or {}).items()}
    return (
        [item["node_id"] for item in evidence.get("spatial_items", []) if item.get("node_id")],
        float(evidence.get("timestamp_s") or 0.0),
        options,
        {
            "question": str(detail.get("question")),
            "gold": str(detail.get("answer_label")),
            "predicted": str(detail.get("predicted_label")),
            "is_correct": bool(detail.get("is_correct")),
        },
    )


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>__TITLE__</title>
<style>
:root { color-scheme: dark; }
body { margin:0; height:100vh; display:flex; flex-direction:column; background:#0b0f0d; color:#e8f1ec;
  font:13px/1.5 Inter,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; overflow:hidden; }
header { padding:10px 16px; border-bottom:1px solid #263932; background:#111815; }
header h1 { margin:0; font-size:14px; } header p { margin:4px 0 0; color:#93a79e; font-size:12px; }
.toolbar { display:flex; gap:10px; align-items:center; padding:8px 16px; border-bottom:1px solid #263932; flex-wrap:wrap; }
.toolbar input, .toolbar select { background:#0d1512; color:inherit; border:1px solid #263932; border-radius:6px; padding:5px 8px; }
.toolbar label { color:#93a79e; font-size:12px; display:flex; gap:5px; align-items:center; }
.legend { margin-left:auto; display:flex; gap:12px; font-size:11px; color:#93a79e; }
.dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:4px; }
main { flex:1; min-height:0; display:flex; }
#stage { flex:1; min-width:0; position:relative; }
canvas { width:100%; height:100%; display:block; cursor:grab; }
#hud { position:absolute; top:8px; left:10px; font:11px monospace; color:#93a79e; pointer-events:none; }
#tip { position:absolute; pointer-events:none; background:rgba(10,16,13,.92); border:1px solid #355248;
  border-radius:6px; padding:5px 8px; font-size:11px; display:none; z-index:5; }
input[type=range] { accent-color:#69d29a; }
</style></head><body>
<header>
  <h1>__TITLE__</h1>
  <p>__SUBTITLE__</p>
</header>
<div class="toolbar">
  <label>Search labels <input id="search" placeholder="pan / stove / sink ..." size="18"></label>
  <label><input type="checkbox" id="onlyMatch"> Matching nodes only</label>
  <label><input type="checkbox" id="showEdges" checked> Proximity edges</label>
  <label><input type="checkbox" id="showCloud"> Point cloud (__CLOUD_POINTS__)</label>
  <label><input type="checkbox" id="showLabels" checked> Labels</label>
  <label><input type="checkbox" id="hidePicFrame" checked> Hide Picture/Frame</label>
  <label>Time <input type="range" id="time" min="0" max="1000" value="1000" style="width:160px"> <span id="clock" style="font:11px monospace"></span></label>
  <div class="legend">
    <span><span class="dot" style="background:#69d29a"></span>Retrieved items</span>
    <span><span class="dot" style="background:#e5b75e"></span>Label match</span>
    <span><span class="dot" style="background:#6fd1d4"></span>Option keywords</span>
    <span><span class="dot" style="background:#e5b75e"></span>Camera path</span>
  </div>
</div>
<main><div id="stage"><canvas id="c"></canvas><div id="hud"></div><div id="tip"></div></div></main>
<script>
const DATA = __DATA__;
const RETRIEVED = new Set(__RETRIEVED__);
const OPTION_TOKENS = __OPTION_TOKENS__;
const META = __META__;

const norm = s => String(s||"").toLowerCase();
const labelTokens = DATA.nodes.map(n => {
  const t = new Set(norm(n.label).split(/[^a-z0-9]+/).filter(x=>x.length>=3));
  let opt = null;
  for (const [letter, tokens] of Object.entries(OPTION_TOKENS)) {
    if ([...tokens].some(tok => t.has(tok) || [...t].some(x => x.includes(tok) && (x.length-tok.length)<=2))) { opt = letter; break; }
  }
  return { t, opt };
});

const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
const hud = document.getElementById("hud");
const tip = document.getElementById("tip");
let W=0, H=0;
function resize(){ W=canvas.width=canvas.clientWidth*devicePixelRatio; H=canvas.height=canvas.clientHeight*devicePixelRatio; }
new ResizeObserver(resize).observe(document.getElementById("stage")); resize();

// orbit camera around target
const target = {x:0,y:0,z:0};
let yaw = 0.6, pitch = 0.9, dist = 12;
function fit(){
  let minX=1e9,maxX=-1e9,minZ=1e9,maxZ=-1e9, minY=1e9,maxY=-1e9;
  for (const n of DATA.nodes){ minX=Math.min(minX,n.x); maxX=Math.max(maxX,n.x); minZ=Math.min(minZ,n.z); maxZ=Math.max(maxZ,n.z); minY=Math.min(minY,n.y); maxY=Math.max(maxY,n.y); }
  target.x=(minX+maxX)/2; target.z=(minZ+maxZ)/2; target.y=(minY+maxY)/2;
  dist=Math.max(4,(maxX-minX+maxZ-minZ)*0.7); pitch=0.9; yaw=0.6;
}
fit();

let drag=null;
canvas.addEventListener("pointerdown",e=>{ drag={x:e.clientX,y:e.clientY,btn:e.button}; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointerup",()=>drag=null);
canvas.addEventListener("pointermove",e=>{
  if(drag){
    const dx=e.clientX-drag.x, dy=e.clientY-drag.y; drag.x=e.clientX; drag.y=e.clientY;
    if(drag.btn===2){ // pan
      const s=dist*0.0016;
      const cx=Math.cos(yaw), sx=Math.sin(yaw);
      target.x += (-dx*cx - dy*sx)*s*0; // horizontal pan along right vector
      target.x += dx*sx*s; target.z += -dx*cx*s; target.y += dy*s;
    } else { yaw += dx*0.006; pitch = Math.min(1.5, Math.max(0.05, pitch - dy*0.006)); }
  }
  const n = pick(e);
  if(n){ tip.style.display="block"; tip.style.left=(e.offsetX+14)+"px"; tip.style.top=(e.offsetY+10)+"px";
    tip.innerHTML = `<b>${n.label}</b> (${n.id})<br>pos ${n.x}, ${n.y}, ${n.z} m<br>obs ${n.obs} · first seen ${n.t0}s`; }
  else tip.style.display="none";
});
canvas.addEventListener("wheel",e=>{ e.preventDefault(); dist*=Math.exp(e.deltaY*0.001); dist=Math.min(80,Math.max(1.2,dist)); },{passive:false});
canvas.addEventListener("contextmenu",e=>e.preventDefault());
function pick(e){
  const r=canvas.getBoundingClientRect(); const px=e.offsetX*devicePixelRatio, py=e.offsetY*devicePixelRatio;
  let best=null, bd=14*devicePixelRatio;
  for(const p of drawn){ const d=Math.hypot(p.sx-px,p.sy-py); if(d<bd+p.r && d<p.r*2.6){bd=d;best=p.n;} }
  return best;
}

const $=id=>document.getElementById(id);
let time=Infinity;
$("time").addEventListener("input",()=>{ time=+$("time").value/1000*DATA.maxT; });

function eye(){
  const cx=Math.cos(pitch)*Math.sin(yaw), cy=Math.sin(pitch), cz=Math.cos(pitch)*Math.cos(yaw);
  return {x:target.x+cx*dist, y:target.y+cy*dist, z:target.z+cz*dist};
}
function project(p, eye, out){
  // camera basis: forward f, right r, up u
  let fx=target.x-eye.x, fy=target.y-eye.y, fz=target.z-eye.z;
  const fl=Math.hypot(fx,fy,fz); fx/=fl; fy/=fl; fz/=fl;
  let rx=fz, ry=0, rz=-fx; const rl=Math.hypot(rx,ry,rz)||1; rx/=rl; rz/=rl;
  const ux=ry*fz-rz*fy, uy=rz*fx-rx*fz, uz=rx*fy-ry*fx;
  const dx=p.x-eye.x, dy=p.y-eye.y, dz=p.z-eye.z;
  const z=dx*fx+dy*fy+dz*fz; if(z<0.05) return false;
  const x=dx*rx+dy*ry+dz*rz, y=dx*ux+dy*uy+dz*uz;
  const f=(H*0.9)/z;
  out.sx=W/2+x*f; out.sy=H/2-y*f; out.depth=z; out.scale=f;
  return true;
}
const COLOR={red:"#ec7f73",orange:"#e6a45f",yellow:"#e5cf64",green:"#7fc8a9",blue:"#86afd8",cyan:"#6fd1d4",purple:"#b89ce5",pink:"#e493b5",brown:"#b19072",gray:"#9aa4a0",black:"#3d4541",white:"#e7ece8"};
function nodeColor(n){ return COLOR[norm(n.color)]||"#8fb8a4"; }
function hashHue(s){ let h=0; for(const c of s) h=(h*31+c.charCodeAt(0))>>>0; return `hsl(${h%360},45%,62%)`; }

const drawn=[];
// ---- point cloud (optional): decode once, splat per frame ----
let cloud=null;
if (DATA.cloud){
  const bin=atob(DATA.cloud.b64); const bytes=new Uint8Array(bin.length);
  for(let i=0;i<bin.length;i++) bytes[i]=bin.charCodeAt(i);
  const view=new DataView(bytes.buffer);
  const n=DATA.cloud.n, step=DATA.cloud.step, c=DATA.cloud.center;
  const P=new Float32Array(n*3), C=new Uint8Array(n*3);
  for(let i=0;i<n;i++){
    const o=i*9;
    P[i*3]  =c[0]+view.getInt16(o,true)*step;
    P[i*3+1]=c[1]+view.getInt16(o+2,true)*step;
    P[i*3+2]=c[2]+view.getInt16(o+4,true)*step;
    C[i*3]=bytes[o+6]; C[i*3+1]=bytes[o+7]; C[i*3+2]=bytes[o+8];
  }
  cloud={n,P,C,img:document.createElement("canvas"),buf:null};
}
function drawCloud(eyeP){
  if(!cloud||!$("showCloud").checked) return;
  if(!cloud.buf||cloud.buf.width!==W||cloud.buf.height!==H){
    cloud.img.width=W; cloud.img.height=H;
    cloud.buf=cloud.img.getContext("2d").createImageData(W,H);
  }
  const data=cloud.buf.data;
  const fx=target.x-eyeP.x, fy=target.y-eyeP.y, fz=target.z-eyeP.z;
  const fl=Math.hypot(fx,fy,fz); fx/=fl; fy/=fl; fz/=fl;
  let rx=fz, ry=0, rz=-fx; const rl=Math.hypot(rx,ry,rz)||1; rx/=rl; rz/=rl;
  const ux=ry*fz-rz*fy, uy=rz*fx-rx*fz, uz=rx*fy-ry*fx;
  const f=(H*0.9);
  const {P,C,n}=cloud;
  for(let i=0;i<n;i++){
    const dx=P[i*3]-eyeP.x, dy=P[i*3+1]-eyeP.y, dz=P[i*3+2]-eyeP.z;
    const z=dx*fx+dy*fy+dz*fz; if(z<0.05||z>80) continue;
    const x=dx*rx+dy*ry+dz*rz, y=dx*ux+dy*uy+dz*uz;
    const s=f/z;
    const sx=(W/2+x*s)|0, sy=(H/2-y*s)|0;
    if(sx<0||sy<0||sx>=W||sy>=H) continue;
    const o=(sy*W+sx)*4;
    data[o]=C[i*3]; data[o+1]=C[i*3+1]; data[o+2]=C[i*3+2]; data[o+3]=255;
  }
  ctx.putImageData(cloud.buf,0,0);
}
function frame(){
  const t = Math.min(time, DATA.maxT);
  $("clock").textContent = "t="+(isFinite(t)?t.toFixed(0):"end")+"s";
  ctx.fillStyle="#0e120f"; ctx.fillRect(0,0,W,H);
  // point cloud first (it is painted with putImageData, which overwrites)
  drawCloud(eye());
  const eyeP=eye(); const o={};
  // ground grid
  ctx.strokeStyle="rgba(96,115,106,.25)"; ctx.lineWidth=1;
  const g=[]; for(let i=-5;i<=5;i++){ g.push([{x:target.x+i,y:0,z:target.z-5},{x:target.x+i,y:0,z:target.z+5}]); g.push([{x:target.x-5,y:0,z:target.z+i},{x:target.x+5,y:0,z:target.z+i}]); }
  ctx.beginPath();
  for(const seg of g){ const a={},b={}; if(project(seg[0],eyeP,a)&&project(seg[1],eyeP,b)){ ctx.moveTo(a.sx,a.sy); ctx.lineTo(b.sx,b.sy);} }
  ctx.stroke();

  const term=norm($("search").value);
  const onlyMatch=$("onlyMatch").checked;
  const showEdges=$("showEdges").checked;
  const showLabels=$("showLabels").checked;
  const hidePF=$("hidePicFrame").checked;
  const matches=n=>!term||norm(n.label).includes(term);
  const visible=n=>(!hidePF||norm(n.label)!=="picture/frame")&&n.t0<=t&&(!onlyMatch||matches(n));

  drawn.length=0;
  // edges
  if(showEdges){
    ctx.strokeStyle="rgba(138,164,154,.18)"; ctx.lineWidth=1; ctx.beginPath();
    const byId=new Map(DATA.nodes.map(n=>[n.id,n])); const ea={},eb={};
    for(const [s,tt] of DATA.edges){
      const a=byId.get(s), b=byId.get(tt);
      if(!a||!b||!visible(a)||!visible(b)) continue;
      if(project(a,eyeP,ea)&&project(b,eyeP,eb)){ ctx.moveTo(ea.sx,ea.sy); ctx.lineTo(eb.sx,eb.sy); }
    }
    ctx.stroke();
  }
  // trajectory
  const pts=DATA.timeline.filter(r=>r.t<=t);
  ctx.strokeStyle="#e5b75e"; ctx.lineWidth=2; ctx.beginPath();
  let started=false; const tp={};
  for(const r of pts){ if(project({x:r.p[0],y:r.p[1],z:r.p[2]},eyeP,tp)){ if(!started){ctx.moveTo(tp.sx,tp.sy);started=true;} else ctx.lineTo(tp.sx,tp.sy);} }
  ctx.stroke();

  // nodes (painter's algorithm: far first)
  const items=DATA.nodes.filter(visible);
  const proj=items.map(n=>{ const p={n}; if(!project(n,eyeP,p)) p.depth=-1; return p; });
  proj.sort((a,b)=>b.depth-a.depth);
  for(const p of proj){
    if(p.depth<0) continue;
    const isRet=RETRIEVED.has(p.n.id);
    const matched=matches(p.n);
    const opt=DATA.nodeOpt[p.n.id];
    let color=nodeColor(p.n);
    let r=Math.max(2.5*devicePixelRatio, Math.min(9*devicePixelRatio, (2+Math.min(p.n.obs,20))*0.5*p.scale*0.035*devicePixelRatio*(dist/12+0.6)));
    r=Math.max(r, 3*devicePixelRatio*(12/dist));
    if(isRet){ ctx.beginPath(); ctx.arc(p.sx,p.sy,r+3*devicePixelRatio,0,7); ctx.strokeStyle="#69d29a"; ctx.lineWidth=2*devicePixelRatio; ctx.stroke(); }
    if(opt){ ctx.beginPath(); ctx.arc(p.sx,p.sy,r+6*devicePixelRatio,0,7); ctx.strokeStyle="#6fd1d4"; ctx.setLineDash([4,3]); ctx.stroke(); ctx.setLineDash([]); }
    ctx.beginPath(); ctx.arc(p.sx,p.sy,r,0,7); ctx.fillStyle=(term&&!matched)?hashHue(p.n.label):color; ctx.globalAlpha=(term&&!matched)?0.25:1; ctx.fill(); ctx.globalAlpha=1;
    if(showLabels&&matched&&(isRet||opt||term||p.n.obs>=3||DATA.nodes.length<=400)){
      ctx.font=`${11*devicePixelRatio}px sans-serif`; ctx.fillStyle="#dfeee6"; ctx.fillText(p.n.label,p.sx+r+2,p.sy-r-2);
    }
    drawn.push(p);
  }
  hud.textContent=`${DATA.nodes.length} nodes · ${DATA.edges.length} edges · showing ${items.length} · Drag to orbit · Right-drag to pan · Scroll to zoom`;
  requestAnimationFrame(frame);
}
DATA.maxT=DATA.timeline.length?DATA.timeline[DATA.timeline.length-1].t:1;
requestAnimationFrame(frame);
</script></body></html>"""


def _load_ply_points(ply_path: Path, budget: int) -> dict[str, Any] | None:
    """Decimate an ASCII PLY and pack it into int16 base64 for embedding.

    Coordinates are quantized relative to the cloud's bounding-box centre with
    a fixed step; the viewer restores metres by multiplying back. Returns
    ``None`` when the file cannot be parsed.
    """
    try:
        text = ply_path.read_text(encoding="ascii", errors="strict")
    except (OSError, UnicodeDecodeError):
        return None
    header_end = text.find("end_header")
    if header_end < 0:
        return None
    vertex_line = next((l for l in text[:header_end].splitlines() if l.startswith("element vertex")), None)
    if vertex_line is None:
        return None
    count = int(vertex_line.split()[2])
    rows = text[header_end + len("end_header") :].split("\n")
    stride = max(1, count // budget)
    pts: list[tuple[float, float, float, int, int, int]] = []
    taken = 0
    for i in range(0, len(rows), stride):
        parts = rows[i].split()
        if len(parts) < 6:
            continue
        try:
            pts.append((float(parts[0]), float(parts[1]), float(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])))
        except ValueError:
            continue
        taken += 1
        if taken >= budget:
            break
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    cx, cy, cz = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, (min(zs) + max(zs)) / 2
    extent = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) or 1.0
    step = extent / 32000.0
    import base64 as _b64

    buf = bytearray()
    for x, y, z, r, g, b in pts:
        buf += (
            int(round((x - cx) / step)).to_bytes(2, "little", signed=True)
            + int(round((y - cy) / step)).to_bytes(2, "little", signed=True)
            + int(round((z - cz) / step)).to_bytes(2, "little", signed=True)
            + bytes((min(255, r), min(255, g), min(255, b)))
        )
    return {
        "n": len(pts),
        "center": [round(cx, 3), round(cy, 3), round(cz, 3)],
        "step": step,
        "b64": _b64.b64encode(bytes(buf)).decode("ascii"),
    }


def build(args: argparse.Namespace) -> Path:
    graph_path = Path(args.graph)
    if not graph_path.is_absolute():
        graph_path = (REPO_ROOT / graph_path).resolve()
    data = _load_graph_data(graph_path, args.max_edges)

    retrieved: list[str] = []
    timestamp = None
    meta: dict[str, Any] = {}
    option_tokens: dict[str, list[str]] = {}
    if args.eval and args.qid:
        eval_path = Path(args.eval)
        if not eval_path.is_absolute():
            eval_path = (REPO_ROOT / eval_path).resolve()
        retrieved, timestamp, options, meta = _retrieved_ids(eval_path, args.qid, graph_path)
        stopwords = {"the", "a", "an", "of", "to", "in", "on", "at", "is", "are", "it", "your", "you", "not", "no", "yes", "and", "or", "is"}
        for letter, text in options.items():
            tokens = sorted({t for t in text.lower().replace("-", " ").split() if len(t) >= 3 and t not in stopwords})
            option_tokens[letter] = tokens
    if args.highlight_label:
        meta["highlight_labels"] = args.highlight_label

    # Precompute option-token matches per node id (cyan rings in the viewer).
    stop = set(option_tokens) and None  # tokens already lowercase
    node_opt: dict[str, str] = {}
    for node in data["nodes"]:
        words = {w for w in str(node["label"]).lower().replace("/", " ").replace("-", " ").split() if len(w) >= 3}
        for letter, tokens in option_tokens.items():
            if words and any(any(w == t or (w in t or t in w) and abs(len(w) - len(t)) <= 2 for t in tokens) for w in words):
                node_opt[node["id"]] = letter
                break
    data["nodeOpt"] = node_opt
    if args.ply:
        ply_path = Path(args.ply)
        if not ply_path.is_absolute():
            ply_path = (REPO_ROOT / ply_path).resolve()
        cloud = _load_ply_points(ply_path, args.ply_points)
        if cloud:
            data["cloud"] = cloud
        else:
            print(f"[warn] could not parse PLY {ply_path}")

    title = args.title or f"Scene Graph 3D — {graph_path.parent.parent.name}"
    subtitle_parts = [f"{len(data['nodes'])} nodes · {len(data['edges'])} near edges · places {len(data['places'])}"]
    if meta:
        subtitle_parts.append(
            f"qid {args.qid}: {meta.get('question','')} · gold {meta.get('gold')} / predicted {meta.get('predicted')} · retrieved {len(retrieved)} highlighted"
        )
    if timestamp is not None:
        subtitle_parts.append(f"t_q={timestamp:.0f}s (Drag the timeline to replay the path)")

    page = (
        _PAGE
        .replace("__TITLE__", html.escape(title))
        .replace("__SUBTITLE__", html.escape(" · ".join(subtitle_parts)))
        .replace("__DATA__", json.dumps(data, ensure_ascii=False))
        .replace("__RETRIEVED__", json.dumps(retrieved))
        .replace("__OPTION_TOKENS__", json.dumps(option_tokens, ensure_ascii=False))
        .replace("__META__", json.dumps(meta, ensure_ascii=False))
        .replace("__CLOUD_POINTS__", f"{data['cloud']['n']} points" if "cloud" in data else "not embedded")
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"[SAVE] {out} ({out.stat().st_size / 1e6:.2f} MB)")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", required=True, help="scene_graph.json path")
    parser.add_argument("--eval", default="", help="evaluation JSON to pull retrieved ids / options from")
    parser.add_argument("--qid", default="", help="question id inside --eval")
    parser.add_argument("--highlight-label", nargs="*", default=[], help="extra label substrings worth noticing")
    parser.add_argument("--max_edges", type=int, default=12000)
    parser.add_argument("--ply", default="", help="dense world-frame PLY to embed (e.g. from tools/export_da3_dense_map.py)")
    parser.add_argument("--ply_points", type=int, default=200000, help="max cloud points embedded")
    parser.add_argument("--title", default="")
    parser.add_argument("--out", default="tmp/graph_3d.html")
    args = parser.parse_args()
    build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
