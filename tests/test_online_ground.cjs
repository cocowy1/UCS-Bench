// Run with node --test tests/test_online_ground.cjs
const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');

function viewer(){
  const element = {classList:{contains:()=>true},getContext:()=>({})};
  const context = vm.createContext({
    document:{querySelector:()=>element,getElementById:()=>element},
    location:{search:''},URLSearchParams,atob,
    ResizeObserver:class {observe(){}},setInterval(){},
    fetch:()=>new Promise(()=>{}),AbortSignal,
    matchMedia:()=>({matches:false}),requestAnimationFrame:()=>1,
    performance:{now:()=>context.clock},clock:0,
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname,'../directme/demo/online_web/app.js'),'utf8'),context);
  return context;
}

function sample(offset=1, visible=true){
  const floor={basis:[[1,0,0],[0,.8,.6],[0,-.6,.8]],offset};
  return {time:10,floor,path:[[0,0,0]],points:Array.from({length:100},(_,i)=>[i/100,visible?1.25:0,0])};
}

test('require ten seconds of clip time even with many consistent snapshots',()=>{
  const {stableGround}=viewer();
  const history=[];
  for(const time of [0,1,2,4,6,8,9.999]){
    const frame={...sample(),time};
    frame.ground=stableGround(history,frame);
    assert.equal(frame.ground,null);
    history.push(frame);
  }
  const ready={...sample(),time:10};
  assert.equal(stableGround(history,ready),ready.floor);
  assert.equal(stableGround(history,{...sample(),time:12,floor:null}),null);
});

test('wait for three confirmed clouds then preserve the plane during occlusion',()=>{
  const {stableGround}=viewer();
  const history=[];
  for(const f of [sample(),sample(),sample(),sample(2),{...sample(),floor:null}]){
    f.ground=stableGround(history,f);
    history.push(f);
  }
  assert.equal(history[0].ground,null);
  assert.equal(history[1].ground,null);
  assert.equal(history[2].ground,history[2].floor);
  assert.equal(history[4].ground,history[2].ground);
  assert.equal(stableGround([sample(),sample()],sample(2)),null);
  assert.equal(stableGround([sample(),sample()],sample(1,false)),null);
  const tilted=sample();
  tilted.floor.basis[1]=[0,1,0];
  assert.equal(stableGround([sample(),tilted],sample()),null);
});

test('transition preserves rigid axes and QA seeks keep the displayed ground',()=>{
  const v=viewer(),frame={ground:sample().floor};
  for(const t of [0,175,350,525,700]){
    v.clock=t;
    const floor=v.displayGround(frame);
    for(const [i,a] of floor.basis.entries()){
      for(const [j,b] of floor.basis.entries()){
        assert.ok(Math.abs(v.inner(a,b)-Number(i===j))<1e-10);
      }
    }
    if(t===700)assert.equal(floor,frame.ground);
  }
  const earlier={ground:null,time:8};
  assert.equal(v.displayGround(earlier),frame.ground);
  assert.equal(earlier.ground,null);
  assert.equal(v.displayGround({segment:1,ground:null}),null);
  assert.equal(v.displayGround(earlier),frame.ground);
  assert.equal(viewer().displayGround(earlier),null);
});

test('a new segment starts with a fresh cloud and ground clock',()=>{
  const v=viewer();
  const previous={...sample(),segment:0,ground:sample().floor};
  const next={...sample(),segment:1,segmentTime:0,time:22};
  assert.equal(v.stableGround([previous,previous,previous],next),null);
  v.input=[previous,next];
  assert.equal(vm.runInContext('frames=input;activeFrames(1).length',v),1);
});

test('camera cone stays in map coordinates for arbitrary optical axes',()=>{
  const v=viewer();
  const pos=[3,4,5];
  for(const axis of [[0,0,1],[0,1,0],[0,-1,0],[.6,0,-.8]]){
    const cone=v.cameraCone(pos,axis,1);
    assert.deepEqual([...cone.tip],pos.map((x,i)=>x+axis[i]));
    for(const p of cone.ring){
      const r=v.subtract(p,pos);
      assert.ok(Math.abs(v.inner(r,axis))<1e-10);
      assert.ok(Math.abs(Math.hypot(...r)-.36)<1e-10);
    }
    vm.runInContext('yaw+=1; pitch-=.4; zoom*=1.3',v);
    assert.deepEqual(v.cameraCone(pos,axis,1),cone);
  }
  assert.equal(v.cameraCone(pos,null),null);
});

test('decode every valid depth pixel and pick the closest sample',()=>{
  const v=viewer();
  const z=Buffer.from(new Float32Array([1,0,3,2]).buffer);
  const raw=Buffer.alloc(28);
  for(let i=0;i<4;i++)for(let b=0;b<4;b++)raw[4*b+i]=z[4*i+b];
  raw.set([10,20,30,40,50,60,70,80,90,100,110,120],16);
  const frame={cloud:{width:2,height:2,count:3,origin:[1,2,3],
    rays:[[1,0,0],[0,1,0],[0,0,1]],data:raw.toString('base64')}};
  v.decodeCloud(frame);
  assert.deepEqual(Array.from(frame.buffer.xyz),[1,2,4,1,5,6,3,4,5]);
  const ids=new Uint32Array(1),out=new Uint32Array(1);
  v.rasterCloud(frame.buffer,[0,0,0,0,0,0,0,0,0,0,1],1,1,[Infinity],out,ids,0);
  assert.equal(ids[0],1);
  assert.deepEqual([...new Uint8Array(out.buffer)],[10,50,90,245]);
});

test('border mask preserves dark objects, dark frames and unpadded views',()=>{
  const v=viewer();
  const bands=dark=>Array.from(v.borderBands(100,100,dark));
  assert.deepEqual(bands(i=>i%100<2 || i%100>=98 || i<200 || i>=9800),[3,3,3,3]);
  assert.deepEqual(bands(i=>i%100<25 && i<4000),[0,0,0,0]);
  assert.deepEqual(bands(()=>true),[0,0,0,0]);
  assert.deepEqual(bands(()=>false),[0,0,0,0]);
});

test('mapping mask controls the raw comparison without inferring another border',()=>{
  const v=viewer();
  const raw=Buffer.alloc(14);
  raw.set([128,128,63,63],4);
  const frame={cloud:{width:2,height:1,count:2,rays:[[1,0,0],[0,1,0],[0,0,1]],
    origin:[0,0,0],data:raw.toString('base64'),excluded:'AQ=='}};
  v.decodeCloud(frame);
  assert.equal(frame.buffer.borderCount,1);
  assert.deepEqual([...frame.buffer.xyz],[1,0,1,0,0,1]);
});

test('fusion uses one current surface, raw mode preserves prior frames and old replays',()=>{
  const context=viewer();
  const bytes=Buffer.alloc(15);
  bytes.writeFloatLE(1.5,0);
  bytes.writeFloatLE(-2,4);
  bytes.writeFloatLE(3,8);
  bytes.set([255,64,32],12);
  const f={points:[],fusion:{count:1,data:bytes.toString('base64')}};
  context.decodeCloud(f);
  assert.deepEqual(Array.from(f.fusedBuffer.xyz),[1.5,-2,3]);
  assert.deepEqual(Array.from(new Uint8Array(f.fusedBuffer.colors.buffer)),[255,64,32,245]);
  const raw=[{},f];
  assert.equal(context.drawFrames(f,raw).length,1);
  assert.equal(context.drawFrames(f,raw)[0].buffer,f.fusedBuffer);
  assert.equal(context.drawFrames({},raw),raw);
  vm.runInContext('useFusion=false',context);
  assert.equal(context.drawFrames(f,raw),raw);
});
