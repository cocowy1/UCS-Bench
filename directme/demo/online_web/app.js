const clip=new URLSearchParams(location.search).get('clip');
const suffix=clip?'?clip='+encodeURIComponent(clip):'';
const $ = id => document.getElementById(id);
const canvas = document.querySelector('canvas'), ctx = canvas.getContext('2d');
let base = 0, frames = [], current = -1, selected = '', playing = true, source = '', count = 0;
let evidence=[], evidenceAt=-1;
let picks=null, manualFloor=null, targets=[], pointerStart;
let yaw, pitch, zoom, last = 0, drag;
function reset() { yaw = .38; pitch = .84; zoom = 1; draw(); }
function visible(f,id){
  return !$('multi').classList.contains('on') || f.hits?.[id]>=2;
}
const GROUND_WARMUP_SECONDS=10;

// Each snapshot only uses candidates and observations available at that time.
function stableGround(history, frame){
  history=history.slice(-4).filter(f=>f.segment===frame.segment);
  const locked=history.at(-1)?.ground;
  if(locked)return locked;
  // Snapshot time is measured from the start of the clip, independent of playback.
  const elapsed=frame.segmentTime ?? frame.time;
  if(!Number.isFinite(elapsed) || elapsed<GROUND_WARMUP_SECONDS)return null;
  const fit=frame.floor;
  if(!fit || history.length<2)return null;
  const recent=[...history.slice(-4),frame];
  const normal=fit.basis[1], camera=frame.path.at(-1);
  const height=fit.offset-inner(normal,camera);
  if(!(height>0))return null;
  const matches=recent.filter(({floor})=>floor &&
    inner(normal,floor.basis[1])>=Math.cos(4*Math.PI/180) &&
    Math.abs(floor.offset-inner(floor.basis[1],camera)-height)<=height*.08);
  if(matches.length<3)return null;

  // Successive fits share samples. Require independent support in three clouds.
  const supported=recent.filter(({points})=>{
    let hits=0;
    for(const point of points){
      if(Math.abs(inner(normal,point)-fit.offset)<height*.05)hits++;
    }
    return hits>=Math.max(12,points.length*.05);
  });
  return supported.length>=3?fit:null;
}

// These transforms belong to the viewer only. Never overwrite the causal
// snapshot or use a later frame's cloud, graph or image when revisiting a question.
const shownGrounds=new Map(), manualGrounds=new Map();
let animatingGround=null, startedAt=0, redraw=0;
function displayGround(frame){
  const saved=shownGrounds.get(frame.segment);
  if(!saved && frame.ground)shownGrounds.set(frame.segment,frame.ground);
  const target=$('level').classList.contains('on') && !manualFloor && (saved || frame.ground);
  if(target!==animatingGround){
    animatingGround=target;
    startedAt=performance.now()-(saved?700:0);
  }
  if(!target)return null;
  const t=Math.min(1,(performance.now()-startedAt)/700);
  if(t>=1 || picks || matchMedia('(prefers-reduced-motion: reduce)').matches)return target;
  if(!redraw)redraw=requestAnimationFrame(()=>{redraw=0;draw();});
  const blend=t*t*(3-2*t);
  // Rebuild orthogonal axes throughout the turn so the cloud stays rigid.
  const down=unit(target.basis[1].map((v,i)=>v*blend+(i===1?1-blend:0)));
  const right=unit(cross(down,[0,0,1]));
  return {basis:[right,down,cross(right,down)],offset:target.offset*blend,blend};
}

function activeFrames(i){
  return frames.slice(0,i+1).filter(f=>f.segment===frames[i].segment);
}

// The cone lives in map space. Its pose and dimensions never depend on orbit angles.
function cameraCone(position, forward, length=.46){
  if(!forward || !(Math.hypot(...forward)>1e-8))return null;
  const axis=unit(forward);
  const right=unit(cross(axis,Math.abs(axis[1])<.95?[0,1,0]:[1,0,0]));
  const up=cross(axis,right);
  const radius=length*.36;
  const tip=position.map((v,i)=>v+length*axis[i]);
  const ring=Array.from({length:40},(_,j)=>{
    const t=j*2*Math.PI/40;
    return position.map((v,i)=>v+radius*(Math.cos(t)*right[i]+Math.sin(t)*up[i]));
  });
  return {tip,ring};
}

function cameraMarker(cone, project){
  const tip=project(cone.tip), rim=cone.ring.map(project);
  const light=unit([-.45,-1,-.55]);
  function paint(vertices,fill,stroke,width){
    ctx.beginPath();
    ctx.moveTo(...vertices[0]);
    for(let i=1;i<vertices.length;i++)ctx.lineTo(...vertices[i]);
    ctx.closePath();
    ctx.fillStyle=fill;ctx.fill();
    ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke();
  }
  ctx.save();
  ctx.lineJoin='round';
  const front=rim.map(([x,y],i)=>{
    const [u,v]=rim[(i+1)%rim.length];
    return (u-x)*(tip[1]-y)-(v-y)*(tip[0]-x)<0;
  });
  let area=0;
  for(let i=0;i<rim.length;i++){
    const j=(i+1)%rim.length;
    const a=rim[i],b=rim[j];
    area+=a[0]*b[1]-a[1]*b[0];
    if(!front[i])continue;
    const origin=cone.ring[i];
    const normal=unit(cross(subtract(cone.ring[j],origin),subtract(cone.tip,origin)));
    const brightness=49+27*Math.max(0,inner(normal,light));
    const color='hsl(32 100% '+brightness+'%)';
    paint([a,b,tip],color,color,.8);
  }
  // The closed base faces the viewer when its projected winding is positive.
  if(area>0)paint(rim,'#d66b16','#ffce84',1.2);
  ctx.beginPath();
  for(let i=0;i<rim.length;i++){
    const j=(i+1)%rim.length;
    if(front[i]!==front[j]){
      ctx.moveTo(...rim[j]);ctx.lineTo(...tip);
    }
    if(front[i] || area>0){
      ctx.moveTo(...rim[i]);ctx.lineTo(...rim[j]);
    }
  }
  ctx.strokeStyle='#64310d';ctx.lineWidth=1;ctx.stroke();
  ctx.restore();
}

// Rasterize once per view, resolving visibility before drawing any graph overlays.
let layer;
// Detect narrow, nearly black strips attached to the image perimeter.
// Never threshold scene colors globally: dark furniture is valid geometry.
function borderBands(width,height,dark){
  function scan(span,length,index){
    const limit=Math.floor(span*.04);
    let k=0;
    for(;k<=limit;k++){
      let hits=0;
      for(let j=0;j<length;j++)if(dark(index(k,j)))hits++;
      if(hits<length*(k===0 ? .95 : .45))break;
    }
    // Reject dark walls or underexposed frames without a clear transition.
    return k>0 && k<=limit?k+1:0;
  }
  return [
    scan(width,height,(k,j)=>j*width+k),
    scan(width,height,(k,j)=>j*width+width-1-k),
    scan(height,width,(k,j)=>k*width+j),
    scan(height,width,(k,j)=>(height-1-k)*width+j)
  ];
}

let hideBorder=true, useFusion=true;
function drawFrames(f,raw){
  return useFusion && f.fusedBuffer ? [{buffer:f.fusedBuffer}] : raw;
}
function decodeFusion(f){
  const {count,data}=f.fusion;
  const raw=atob(data);
  if(raw.length!==15*count)throw Error('Invalid fusion payload');
  const xyz=new Float32Array(count*3), bytes=new Uint8Array(xyz.buffer), rgba=new Uint8Array(count*4);
  for(let i=0;i<bytes.length;i++)bytes[i]=raw.charCodeAt(i);
  for(let i=0;i<count;i++){
    for(let a=0;a<3;a++)rgba[4*i+a]=raw.charCodeAt(bytes.length+3*i+a);
    rgba[4*i+3]=245;
  }
  f.fusedBuffer={xyz,colors:new Uint32Array(rgba.buffer),count,borderCount:0,dense:false};
  delete f.fusion.data;
}
function decodeCloud(frame){
  if(frame.fusion)decodeFusion(frame);
  const cloud=frame.cloud;
  const count=cloud?.count ?? frame.points.length;
  const xyz=new Float32Array(count*3), rgba=new Uint8Array(count*4);
  let borderCount=0;
  if(cloud){
    const {width,height,rays,origin}=cloud, n=width*height;
    const raw=atob(cloud.data);
    if(raw.length!==7*n)throw Error('Incomplete cloud');
    const depth=new Float32Array(n), bytes=new Uint8Array(depth.buffer);
    for(let b=0;b<4;b++)for(let i=0;i<n;i++)bytes[4*i+b]=raw.charCodeAt(b*n+i);
    const excluded=cloud.excluded?atob(cloud.excluded):null;
    const mapped=frame.quality?.valid_region_mask!==undefined;
    const [left,right,top,bottom]=mapped || excluded?[0,0,0,0]:borderBands(width,height,i=>depth[i]>0 &&
      raw.charCodeAt(4*n+i)<16 && raw.charCodeAt(5*n+i)<16 && raw.charCodeAt(6*n+i)<16);
    let kept=0;
    for(let i=0;i<n;i++){
      const d=depth[i]; if(!d)continue;
      const u=i%width, v=Math.floor(i/width);
      // Put padded samples at the end so the original cloud stays available.
      const edge=excluded ? excluded.charCodeAt(i>>3)&(1<<(i&7))
        : u<left || u>=width-right || v<top || v>=height-bottom;
      const j=edge?count-1-borderCount++:kept++;
      for(let a=0;a<3;a++){
        const row=rays[a];
        xyz[3*j+a]=origin[a]+d*(row[0]*u+row[1]*v+row[2]);
        rgba[4*j+a]=raw.charCodeAt((4+a)*n+i);
      }
      rgba[4*j+3]=245;
    }
    if(kept+borderCount!==count)throw Error('Invalid depth count');
    delete frame.cloud;
  }else{
    frame.points.forEach((p,i)=>{
      xyz.set(p.slice(0,3),3*i);rgba.set([...p.slice(3),245],4*i);
    });
  }
  frame.buffer={xyz,colors:new Uint32Array(rgba.buffer),count,borderCount,dense:!!cloud};
}

// Project every point into a single depth buffer. Keep only the closest
// visible sample per screen pixel for both the display and manual picking.
function rasterCloud(buffer,transform,w,h,depth,out,ids,offset){
  const {xyz,colors,dense}=buffer;
  const count=buffer.count-(hideBorder?buffer.borderCount:0);
  const [ux,uy,uz,u0,vx,vy,vz,v0,dx,dy,dz]=transform;
  const radius=dense?0:1;
  for(let i=0;i<count;i++){
    const x=xyz[3*i],y=xyz[3*i+1],z=xyz[3*i+2];
    const u=Math.floor(ux*x+uy*y+uz*z+u0+.5),v=Math.floor(vx*x+vy*y+vz*z+v0+.5);
    if(u<radius || v<radius || u>=w-radius || v>=h-radius)continue;
    const distance=dx*x+dy*y+dz*z;
    const center=v*w+u;
    if(dense){
      if(distance>=depth[center])continue;
      depth[center]=distance;
      out[center]=colors[i];
      if(ids)ids[center]=offset+i+1;
    }else{
      for(const pos of [center,center-1,center+1,center-w,center+w]){
        if(distance>=depth[pos])continue;
        depth[pos]=distance;
        out[pos]=colors[i];
        if(ids)ids[pos]=offset+i+1;
      }
    }
  }
}
function draw() {
  const f = frames[current];
  if (!f) return;
  const w = canvas.clientWidth, h = canvas.clientHeight, d = devicePixelRatio;
  canvas.width = w*d; canvas.height = h*d; ctx.scale(d,d);
  const automatic=displayGround(f);
  const enabled=$('level').classList.contains('on');
  const floor=enabled && (manualFloor || automatic);
  targets=[];
  $('plane').textContent=picks?'Pick three spaced-out floor points · '+picks.length+'/3'
    :!enabled?'Original coordinates'
    :manualFloor?'Manual floor Y = 0'
    :automatic?.blend!==undefined?'Leveling floor…'
    :automatic?'Floor locked · Y = 0 · Rotation '+automatic.angle+'°'
    :(f.segmentTime??f.time)<GROUND_WARMUP_SECONDS?'Collecting points · '+Math.floor(f.segmentTime??f.time)+' / '+GROUND_WARMUP_SECONDS+' s'
    :'Floor not found · Try 3-point leveling';
  function aligned(p){
    if(!floor)return p;
    const q=floor.basis.map(row=>row[0]*p[0]+row[1]*p[1]+row[2]*p[2]);
    q[1]-=floor.offset;
    return q;
  }
  const visibleFrames=activeFrames(current);
  const points=f.path.map(aligned);
  for(const frame of visibleFrames){
    for(let i=0;i<frame.points.length;i+=53)points.push(aligned(frame.points[i]));
  }
  if(points.length<10)points.push(...Object.values(f.nodes).map(n=>aligned(n.slice(1))));
  if(floor)points.push([0,0,0]);
  const co=Math.cos(yaw), si=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
  const blend=floor?(floor.blend ?? 1):0;
  const ground=Math.max(...points.map(p=>p[1]))*(1-blend);
  function view([x,y,z]){
    return [x*co-z*si, y*cp-(z*co+x*si)*sp];
  }
  // Fit the projected cloud, keeping the whole trajectory in view even on narrow screens.
  const projected=points.map(view);
  const limits=[0,1].map(axis=>{
    const coords=projected.map(p=>p[axis]).sort((a,b)=>a-b);
    const trim=Math.floor(coords.length*.01);
    const path=projected.slice(0,f.path.length).map(p=>p[axis]);
    return [Math.min(coords[trim],...path),Math.max(coords[coords.length-1-trim],...path)];
  });
  const [cx,cy]=limits.map(([min,max])=>(min+max)/2);
  const scale=zoom*Math.min(w*.89/Math.max(.5,limits[0][1]-limits[0][0]),
                             h*.81/Math.max(.5,limits[1][1]-limits[1][0]));
  const project=p=>projectAligned(aligned(p));
  function projectAligned(p){
    const [x,y]=view(p);
    return [w/2+scale*(x-cx),h/2+scale*(y-cy)];
  }
  function line(a,b,color,width=1) {
    ctx.strokeStyle=color; ctx.lineWidth=width; ctx.beginPath();
    ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
  }
  function dot(p,r,color) {
    ctx.fillStyle=color; ctx.beginPath(); ctx.arc(...p,r,0,2*Math.PI); ctx.fill();
  }
  for(let i=-10;i<=10;i++){
    line(projectAligned([i,ground,-10]),projectAligned([i,ground,10]),'#213244');
    line(projectAligned([-10,ground,i]),projectAligned([10,ground,i]),'#213244');
  }
  if ($('cloud').classList.contains('on')) {
    layer ??= document.createElement('canvas');
    if(layer.width!==w || layer.height!==h){layer.width=w;layer.height=h;}
    const raster=layer.getContext('2d'), pixels=raster.createImageData(w,h);
    const depth=new Float32Array(w*h).fill(Infinity);
    const axes=floor?.basis || [[1,0,0],[0,1,0],[0,0,1]];
    const [u0,v0]=project([0,0,0]);
    const du=[],dv=[],dz=[];
    for(let j=0;j<3;j++){
      const x=axes[0][j],y=axes[1][j],z=axes[2][j],forward=z*co+x*si;
      du.push(scale*(x*co-z*si));
      dv.push(scale*(y*cp-forward*sp));
      dz.push(forward*cp+y*sp);
    }
    const transform=[...du,u0,...dv,v0,...dz];
    const out=new Uint32Array(pixels.data.buffer),ids=picks?new Uint32Array(w*h):null;
    let offset=0;
    const layers=drawFrames(f,visibleFrames);
    for(const frame of layers){
      rasterCloud(frame.buffer,transform,w,h,depth,out,ids,offset);
      offset+=frame.buffer.count;
    }
    if(ids)targets={ids,w,h,visibleFrames:layers};
    raster.putImageData(pixels,0,0);
    ctx.drawImage(layer,0,0);
  }
  const camera=f.path.at(-1);
  const cone=cameraCone(camera,f.forward);
  const loc = id => project(f.nodes[id].slice(1));
  if ($('graph').classList.contains('on')) {
    const present=id=>f.objectHistory?.[id]?.state!=='vacated';
    const trail=f.objectHistory?.[selected]?.observations || [];
    for(let i=1;i<trail.length;i++){
      line(project(trail[i-1].slice(2)),project(trail[i].slice(2)),'#ffbd70');
    }
    if(selected)for(const [a,b] of f.edges)if(present(a)&&present(b)&&[a,b].includes(selected))line(loc(a),loc(b),'#fff3a6');
    const ids=Object.keys(f.nodes).filter(id=>present(id) && visible(f,id) &&
      (!f.hits || f.hits[id]>=2 || id===selected || (evidenceAt===base+current && evidence.includes(id))));
    ids.sort((a,b)=>(f.hits?.[b]||0)-(f.hits?.[a]||0));
    for (const id of ids) {
      const active=evidenceAt===base+current && evidence.includes(id);
      dot(loc(id),active?6:3.4,active?'#ff98d5':({moved:'#ffbd70',unseen:'#91a5be'})[f.objectHistory?.[id]?.state] || '#67eed0');
    }
    const occupied=[], labels=new Set();
    const marker=cone?[cone.tip,...cone.ring].map(project):[project(camera)];
    const xs=marker.map(p=>p[0]),ys=marker.map(p=>p[1]);
    const leftEdge=Math.min(...xs)-4,rightEdge=Math.max(...xs)+4;
    const topEdge=Math.min(...ys)-4,bottomEdge=Math.max(...ys)+4;
    ctx.font='12px system-ui';
    for (const id of [selected,...ids]) {
      if(!f.nodes[id] || !visible(f,id) || occupied.length>=7) continue;
      const [x,y]=loc(id), title=f.nodes[id][0], width=ctx.measureText(title).width+12;
      if(labels.has(title) && !evidence.includes(id))continue;
      const left=Math.max(0,Math.min(w-width,x+7)), top=Math.max(0,Math.min(h-21,y-21));
      if(left<rightEdge && left+width>leftEdge && top<bottomEdge && top+21>topEdge)continue;
      if(occupied.some(([a,b,c])=>left<a+c && left+width>a && Math.abs(top-b)<24)) continue;
      occupied.push([left,top,width]); labels.add(title);
      ctx.fillStyle=id===selected?'#ffcf81':'#081b24e6'; ctx.fillRect(left,top,width,21);
      ctx.fillStyle=id===selected?'#081b24':'#dcfffa'; ctx.fillText(title,left+6,top+15);
    }
  }
  for(let i=1;i<f.path.length;i++) line(project(f.path[i-1]),project(f.path[i]),'#ffb363',3);
  if(cone)cameraMarker(cone,project);
  else dot(project(camera),4,'#ffb363');
  if(picks)for(const p of picks)dot(project(p),6,'#ff537c');
  if(f.nodes[selected]) dot(loc(selected),7,'#ffcf81');
}
const stateLabels={moved:'Likely moved',observed:'Visible',unseen:'Last seen',vacated:'Likely gone'};
function observationHistory(f,history){
  const panel=$('observationLog');
  panel.replaceChildren();
  panel.hidden=!history;
  if(!history)return;
  panel.append(stateLabels[history.state]+' · '+history.observations.length+(history.observations.length===1?' observation':' observations')+' · Click to replay');
  for(const [index,time,...xyz] of [...history.observations].reverse()){
    const target=frames.findIndex(x=>x.segment===f.segment && x.index===index);
    const button=document.createElement('button');
    button.textContent=time.toFixed(1)+'s   '+xyz.map(v=>v.toFixed(2)).join('  ');
    button.disabled=target<0;
    button.title=target<0?'Frame unavailable':'Go to frame '+index;
    button.onclick=()=>{play(false);show(target);};
    panel.append(button);
  }
}
function objects(){
  const f=frames[current]; if(!f)return;
  const needle=$('search').value.trim().toLowerCase();
  const node=f.nodes[selected];
  observationHistory(f,f.objectHistory?.[selected]);
  $('detail').textContent=node ? node[0]+' · XYZ '+node.slice(1).map(v=>v.toFixed(2)).join(', ') : 'Select an object to locate it.';
  $('list').replaceChildren();
  for(const [id,[label]] of Object.entries(f.nodes)){
    if(!visible(f,id)) continue;
    if(!(label+' '+id).toLowerCase().includes(needle)) continue;
    const button=document.createElement('button'), tag=document.createElement('span');
    button.textContent=label;
    const state=f.objectHistory?.[id]?.state;
    if(state)button.dataset.state=state;
    tag.textContent=(state?stateLabels[state]+' · ':'')+id.replace('entity_','#'); button.append(tag);
    button.classList.toggle('on',id===selected);
    button.onclick=()=>{selected=selected===id?'':id;objects();draw();};
    $('list').append(button);
  }
  if(!$('list').children.length) $('list').textContent='No matches';
}
function show(i){
  const f=frames[i]; if(!f)return;
  if(frames[current]?.segment!==f.segment){
    manualFloor=manualGrounds.get(f.segment) || null;
    picks=null; selected='';
    $('manual').textContent=manualFloor?'Auto level':'3-point level';
  }
  current=i;
  $('segment').hidden=!f.segment;
  $('segment').textContent='Local map '+(1+f.segment)+' · Separate view due to unreliable alignment';
  $('multi').hidden=!f.hits;
  updateAsk();
  last=performance.now(); $('seek').value=i;
  $('clock').textContent=f.time.toFixed(1)+' s';
  document.querySelectorAll('img').forEach((img,k)=>{
    img.hidden=!f.images[k]; if(!img.hidden)img.src=f.images[k];
  });
  const masked=activeFrames(i).reduce((sum,x)=>sum+x.buffer.borderCount,0);
  const fused=useFusion && !!f.fusedBuffer;
  $('fusion').hidden=$('fusionStats').hidden=!f.fusion;
  $('fusion').classList.toggle('on',fused);
  if(f.fusion){
    const {size,merged,added,removed,removed_total}=f.fusion;
    $('fusion').textContent=fused?'Voxel fusion · '+(size*100).toFixed(1)+' cm  ⇄  Show raw stack':'Frame stack  ⇄  Show voxel fusion';
    $('fusionStats').textContent='Voxels added '+added.toLocaleString()+' · merged '+merged.toLocaleString()+
      ' · removed '+removed.toLocaleString()+' (total '+removed_total.toLocaleString()+')';
  }
  $('border').hidden=!masked || fused;
  $('border').textContent=hideBorder?'Borders filtered · '+masked.toLocaleString()+' points · Show original':'Raw cloud · Filter borders';
  const stats={Frame:f.index,Objects:Object.keys(f.nodes).length,Edges:f.edges.length,
    Points:fused?f.fusedBuffer.count:activeFrames(i).reduce((sum,x)=>sum+x.buffer.count,0)-(hideBorder?masked:0)};
  $('stats').innerHTML=Object.entries(stats).map(([k,v])=>'<div>'+v.toLocaleString()+'<span>'+k+'</span></div>').join('');
  const q=f.quality;
  $('quality').hidden=!q;
  if(q){
    const lines=['Poses '+q.accepted+'/'+q.requested+' · Overlap '+q.overlap,
      'Retried '+q.retries+' · Rejected '+q.rejected];
    if(q.registration?.attempts)lines.push(q.registration.recovered?'Alignment recovered':'Alignment failed · New local map');
    if(q.masked_depth_pixels!==undefined)lines.push('Border pixels removed this frame '+q.masked_depth_pixels.toLocaleString());
    if(q.projected) lines.push('Outside boxes '+q.outside_box+'/'+q.projected+' · Median offset '+q.median_offset_px+' px');
    $('quality').textContent=lines.join('\n');
    $('quality').classList.toggle('warn',q.rejected>0||q.outside_box>0);
  }
  $('cloud').disabled=!stats.Points;
  objects(); draw();
}
function play(value){ playing=value; $('play').textContent=value?'Pause':'Play'; }
$('play').onclick=()=>{
  if(!playing && current===frames.length-1)show(0);
  play(!playing);
};
$('seek').oninput=e=>{play(false);show(+e.target.value);};
$('search').oninput=objects;
$('fusion').onclick=()=>{useFusion=!useFusion;show(current);};
$('border').onclick=()=>{
  hideBorder=!hideBorder;
  show(current);
};
$('reset').onclick=reset;
$('level').onclick=()=>{
  $('level').setAttribute('aria-pressed',$('level').classList.toggle('on'));
  draw();
};
for(const id of ['graph','cloud'])$(id).onclick=()=>{$(id).classList.toggle('on');draw();};
function cross(a,b){
  return a.map((_,i)=>a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3]);
}
function unit(v){const len=Math.hypot(...v);return v.map(x=>x/len);}
function subtract(a,b){return a.slice(0,3).map((x,i)=>x-b[i]);}
function inner(a,b){return a.reduce((sum,x,i)=>sum+x*b[i],0);}
$('manual').onclick=()=>{
  if(picks || manualFloor){
    if(current>=0)manualGrounds.delete(frames[current].segment);
    picks=null; manualFloor=null;
    $('manual').textContent='3-point level';
  }else{
    play(false);
    $('cloud').classList.add('on');
    picks=[];
    $('manual').textContent='Cancel';
  }
  draw();
};
canvas.onpointerup=e=>{
  if(!picks || !pointerStart || Math.hypot(e.clientX-pointerStart[0],e.clientY-pointerStart[1])>4)return;
  let nearest, distance=14;
  if(!targets.ids)return;
  const {ids,w,h,visibleFrames}=targets;
  let index=-1;
  for(let y=Math.max(0,Math.floor(e.offsetY)-14);y<Math.min(h,e.offsetY+14);y++){
    for(let x=Math.max(0,Math.floor(e.offsetX)-14);x<Math.min(w,e.offsetX+14);x++){
      const gap=Math.hypot(x-e.offsetX,y-e.offsetY);
      if(ids[y*w+x] && gap<distance){distance=gap;index=ids[y*w+x]-1;}
    }
  }
  if(index<0)return;
  for(const {buffer} of visibleFrames){
    if(index<buffer.count){nearest=Array.from(buffer.xyz.subarray(3*index,3*index+3));break;}
    index-=buffer.count;
  }
  if(!nearest || picks.some(p=>p.every((x,i)=>x===nearest[i])))return;
  picks.push(nearest);
  if(picks.length===3){
    const [a,b,c]=picks;
    const normal=cross(unit(subtract(b,a)),unit(subtract(c,a)));
    if(!(Math.hypot(...normal)>.12)){
      picks.pop(); draw(); $('plane').textContent='Points nearly collinear. Pick another third point.';return;
    }
    let down=unit(normal);
    if(inner(down,subtract(a,frames[current].path.at(-1)))<0)down=down.map(x=>-x);
    const right=unit(cross(down,Math.abs(down[2])<.95?[0,0,1]:[0,1,0]));
    manualFloor={basis:[right,down,cross(right,down)],offset:inner(down,a)};
    picks=null;
    manualGrounds.set(frames[current].segment,manualFloor);
    $('manual').textContent='Auto level';
    $('level').classList.add('on');
    $('level').setAttribute('aria-pressed','true');
  }
  draw();
};
canvas.onpointerdown=e=>{pointerStart=[e.clientX,e.clientY];drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);};
canvas.onlostpointercapture=()=>drag=null;
canvas.onpointermove=e=>{
  if(!drag)return;
  yaw+=(e.clientX-drag[0])/125;
  pitch=Math.max(-1.55,Math.min(1.55,pitch+(e.clientY-drag[1])/125));
  drag=[e.clientX,e.clientY]; scheduleDraw();
};
let pendingDraw=false;
function scheduleDraw(){
  if(pendingDraw)return;
  pendingDraw=true;
  requestAnimationFrame(()=>{pendingDraw=false;draw();});
}
canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.2,Math.min(8,zoom*Math.exp(-e.deltaY*.001)));scheduleDraw();};
new ResizeObserver(draw).observe(canvas);
reset();
async function get(url){
  const response=await fetch(url,{signal:AbortSignal.timeout(45000)});
  if(!response.ok)throw Error(response.status);
  return response.json();
}
async function sync(){
  let delay=750;
  try{
    const info=await get('/state'+suffix);
    source=info.mode;
    if(info.library && !catalog){
      catalog=await get('/catalog');
      initLibrary(info.dataset);
    }
    $('qa').hidden=!info.qa;
    const start=info.start || 0;
    if(start>base){
      frames.splice(0,start-base);
      current=Math.max(-1,current-(start-base));
      base=start;
    }
    count=info.count-base;
    $('mode').textContent=source==='Replay'?'SCAL3R · Replay':source+' · Mapping';
    $('status').textContent=info.status+' · '+count+(source==='Replay'?' frames':' commits');
    while(frames.length<count){
      const length=Math.min(4,count-frames.length);
      const batch=await Promise.all(Array.from({length},(_,i)=>get('/frame/'+(base+frames.length+i)+suffix)));
      for(const frame of batch){
        decodeCloud(frame);
        frame.ground=stableGround(frames,frame);
        frames.push(frame);
        $('seek').max=frames.length-1;
        if(current<0)show(0);
      }
      if(info.dataset?.length)updateBank(info.dataset.filter(t=>t.commit<base+frames.length));
    }
    updateBank(info.dataset || []);
    if(datasetMode && !topic() && !asking)locate();
    updateAsk();
    if(['Ready','Finished'].includes(info.status)){
      if(clip && topics.some(t=>t.qid===clip)){
        $('topic').value=clip;
        switchMode(true);
      }
      return;
    }
  }catch(e){
    if(e.message==='410'){location.replace('/');return;}
    $('status').textContent='Reconnecting…';delay=2000;
  }
  setTimeout(sync,delay);
}
setInterval(()=>{
  if(!playing || current<0)return;
  const interval=frames[current+1]?.time-frames[current].time;
  if(performance.now()-last<1000*(interval>0?interval:1)/+$('speed').value)return;
  if(current+1<frames.length)show(current+1);
  else if(frames.length===count && /^(Ready|Finished)/.test($('status').textContent))play(false);
},60);
let asking=false;
$('multi').onclick=()=>{
  $('multi').classList.toggle('on');
  selected=''; objects(); draw();
};
let datasetMode=false, topics=[];
const topic=()=>topics.find(t=>t.qid===$('topic').value);
function updateAsk(){
  if(catalog){
    const loaded=!!topic() && topic().qid===$('pick').value;
    $('loadClip').hidden=$('preview').hidden=loaded;
    $('loadClip').textContent=topics.some(t=>t.qid===$('pick').value)?'Jump to clip':'Load question and map';
  }
  $('anchor').textContent=current<0?'Waiting for frames':'Frame '+frames[current].index;
  $('ask').disabled=asking || loading || current<0 || (datasetMode && !topic());
}
function clearReply(){
  $('reason').hidden=true;
  $('answer').textContent=datasetMode && catalog && topic()?.qid!==$('pick').value?'Load the clip to answer this question.':datasetMode?'Submit to compare the model and reference answers.':'Answers use the current view and earlier scene memory.';
  $('evidence').textContent='';
  $('prompts').hidden=true;
  evidence=[]; draw();
}
function locate(){
  const item=topic();
  for(const id of ['scope','stem','choices'])$(id).hidden=!!catalog && item?.qid!==$('pick').value;
  $('topic').hidden=!item || !!catalog;
  $('scope').textContent=!item && catalog?'Load a question or wait for mapping to finish.':!item && frames.length<count?'Loading frames and questions…':item
    ? item.video+' · '+item.timestamp+' · '+item.category+'\nClip '+item.first+'–'+item.last+' s'
    :'No matching questions. Enable --qa-file and load the relevant clip.';
  $('stem').textContent=item?.question || '';
  $('choices').textContent=item?Object.entries(item.options).map(([k,v])=>k+'. '+v).join('\n'):'';
  if(item){play(false);show(item.commit-base);}
  clearReply(); updateAsk();
}
function updateBank(items){
  if(JSON.stringify(items)===JSON.stringify(topics))return;
  const prev=topic();
  topics=items;
  $('topic').replaceChildren(...items.map(t=>new Option(t.timestamp+' · '+t.qid,t.qid)));
  if(items.some(t=>t.qid===prev?.qid))$('topic').value=prev.qid;
  if(datasetMode && topic()?.commit!==prev?.commit)locate();
}
function switchMode(data){
  datasetMode=data;
  $('bank').hidden=!data;
  $('question').hidden=$('question').disabled=data;
  $('ask').textContent=data?'Jump and answer':'Ask';
  for(const id of ['liveTab','dataTab']){
    const active=(id==='dataTab')===data;
    $(id).classList.toggle('on',active);
    $(id).setAttribute('aria-pressed',active);
  }
  if(data)locate(); else {clearReply();updateAsk();}
}
$('liveTab').onclick=()=>switchMode(false);
$('dataTab').onclick=()=>switchMode(true);
$('topic').onchange=locate;
function displayReply(result,commit,question){
  evidence=result.nodes; evidenceAt=commit;
  $('answer').textContent=result.reference
    ?'Model choice '+(result.choice || (result.explanation?'No clear choice':result.answer))+'    ·    Reference answer '+result.reference
    :question+'\n'+result.answer;
  $('reason').hidden=!result.explanation;
  $('explanation').textContent=result.explanation || '';
  if(result.explanation && result.choice && result.choice!==result.reference){
    $('explanation').textContent+='\n⚠ The answers differ. Check the frames.';
  }
  $('evidence').textContent='Frame '+result.index+' · '+result.seconds+' s · Input frames '+result.frames.join(', ')+(evidence.length?' · Retrieved nodes in pink':'');
  $('prompts').hidden=!result.prompt;
  $('system').textContent=result.system || '';
  $('prompt').textContent=(result.prompt || '')+(result.followup?'\n\nFollow-up prompt\n'+result.followup:'');
  draw();
}
$('qa').onsubmit=async event=>{
  event.preventDefault();
  const item=datasetMode?topic():null;
  const question=item?item.question:$('question').value.trim();
  if(asking || loading || current<0 || !question || (datasetMode && !item))return;
  play(false);
  if(item)show(item.commit-base);
  const commit=base+current;
  asking=true;
  for(const id of ['liveTab','dataTab','topic','history','library'])$(id).inert=true;
  updateAsk(); clearReply();
  $('answer').textContent='Frame '+frames[current].index+' · Qwen is answering. The first request may take longer…';
  try{
    const response=await fetch('/ask'+suffix,{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(item?{qid:item.qid,commit}:{question,commit}),signal:AbortSignal.timeout(300000)});
    if(!response.ok)throw Error(response.status===400?'The question or frame changed. Select it again.':'Inference failed. Check the server logs.');
    const result=await response.json();
    displayReply(result,commit,question);
    const entry=document.createElement('button');
    entry.type='button';
    entry.textContent='#'+result.index+' · '+(item?item.qid:question);
    entry.onclick=()=>{
      play(false);
      if(item && topics.some(t=>t.qid===item.qid))$('topic').value=item.qid;
      switchMode(!!item);
      if(!item)$('question').value=question;
      if(commit>=base)show(commit-base);
      displayReply(result,commit,question);
      if(commit<base)$('evidence').textContent+=' · Snapshot expired';
    };
    $('history').prepend(entry);
    if($('history').childElementCount>10)$('history').lastChild.remove();
  }catch(error){$('answer').textContent=error.message;}
  finally{
    asking=false;
    for(const id of ['liveTab','dataTab','topic','history','library'])$(id).inert=false;
    updateAsk();
  }
};
let catalog, loading=false;
function initLibrary(items){
  $('library').hidden=false;
  const videos=Object.keys(catalog).sort();
  $('total').textContent=videos.length+' videos · '+Object.values(catalog).reduce((n,rows)=>n+rows.length,0)+' questions';
  const initial=videos.find(v=>catalog[v].some(t=>t.qid===clip)) || items[0]?.video;
  function preview(){
    const row=catalog[$('video').value]?.find(t=>t.qid===$('pick').value);
    $('preview').textContent=row?.question || 'No matching videos';
    const pending=row?.qid!==topic()?.qid;
    for(const id of ['scope','stem','choices'])$(id).hidden=pending;
    clearReply();
    $('loading').textContent='';
    $('loadClip').disabled=!row;

  }
  function questions(){
    const rows=catalog[$('video').value] || [];
    $('pick').replaceChildren(...rows.map(t=>new Option(t.timestamp+' · '+t.question,t.qid)));
    if(rows.some(t=>t.qid===clip))$('pick').value=clip;
    preview();
  }
  function filter(){
    const term=$('filterVideo').value.trim().toLowerCase();
    const matches=videos.filter(v=>v.toLowerCase().includes(term));
    $('video').replaceChildren(...matches.map(v=>new Option(v+' · '+catalog[v].length+' questions',v)));
    if(matches.includes(initial))$('video').value=initial;
    questions();
  }
  $('filterVideo').oninput=filter;
  $('filterVideo').onkeydown=e=>{if(e.key==='Enter')e.preventDefault();};
  $('video').onchange=questions;
  $('pick').onchange=preview;
  filter();
}
$('loadClip').onclick=async()=>{
  const qid=$('pick').value;
  if(!qid || loading || asking)return;
  if(topics.some(t=>t.qid===qid)){
    $('topic').value=qid;
    locate();
    $('loading').textContent='Clip selected';
    return;
  }
  loading=true; play(false); updateAsk();
  $('library').inert=true;
  const start=Date.now();
  const progress=()=>$('loading').textContent='Mapping up to 24 frames · '+Math.floor((Date.now()-start)/1000)+' s';
  progress();
  const timer=setInterval(progress,1000);
  try{
    const response=await fetch('/load',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({qid}),signal:AbortSignal.timeout(300000)});
    if(!response.ok)throw Error(({409:'Mapping is already in progress. Try again shortly.',422:'The source frame is missing. Choose another question.'})[response.status] || 'Mapping failed. Retry or choose another question.');
    location.assign('/?clip='+encodeURIComponent(qid));
  }catch(e){
    $('loading').textContent=e.message;
    loading=false; $('library').inert=false; updateAsk();
  }finally{clearInterval(timer);}
};
sync();
