import {test} from 'node:test';
import assert from 'node:assert/strict';
import {alignmentKey,fitFrame} from './frame.mjs';
import {MapDisplay,levelCode,cellSurface} from './tracking.mjs';
import {readFileSync} from 'node:fs';
const model=JSON.parse(readFileSync(new URL('../temporal_vote/time.json',import.meta.url),'utf8'));
const app={geoToStation:(key,latitude,longitude)=>({x:longitude,z:latitude}),
  stationToGeo:(key,x,z)=>({latitude:z,longitude:x})};
const st={id:'st-0205',key:'ddp'};
const hash='a'.repeat(64);
const controls=()=>({station:st.id,map:hash,registration:alignmentKey(app,st,hash),source:'survey_control',level:'B1',floor:-1,reviewed:true,
  samples:[[0,0],[30,0],[0,20],[30,20]].map(([x,z],j)=>({x,z,id:'p'+j,role:j===3?'check':'fit',longitude:60-z,latitude:x-8}))});
const field=()=>({station:st.id,status:'mapped',ms:500,sensorMs:400,floor:'B1',point:[1,6,2]});
test('held position never affects the transform and wrong bearing blocks export',()=>{
  const c=controls();
  const ref=fitFrame(app,st,hash,c);
  assert(ref.locate(-7,58).every((v,j)=>Math.abs(v-1-j)<1e-9));
  const {latitude,longitude,...s}=ref.sample(field(),510);
  assert(Math.hypot(latitude+7,longitude-58)<1e-9);
  assert.deepEqual(s,{station:st.id,floor:-1,available_ms:510,sensor_ms:400,status:'confirmed'});
  c.samples[3].longitude+=8;
  const r=fitFrame(app,st,hash,c);
  assert(r.stats.maxFitM<1e-9);
  assert(Math.abs(r.stats.maxCheckM-8)<1e-9);
  assert.equal(r.sample(field(),510).status,'unconfirmed');
  assert.throws(()=>r.locate(-7,58));
});
test('no cross-station, scaled diagram, unreviewed, wrong level or late display',()=>{
  const c=controls();
  assert.throws(()=>fitFrame(app,st,'b'.repeat(64),c));
  const rotated={...app,stationToGeo:(k,x,z)=>({latitude:x,longitude:-z})};
  assert.throws(()=>fitFrame(rotated,st,hash,c));
  assert.throws(()=>fitFrame(app,st,hash,{...c,registration:undefined}));
  assert.throws(()=>fitFrame(app,{...st,id:'st-0222'},hash,c));
  const f=fitFrame(app,st,hash,c);
  assert.equal(f.sample({...field(),floor:'B2'},510).status,'unconfirmed');
  assert.equal(f.sample(field(),902).status,'unconfirmed');
  c.reviewed=false;
  assert.equal(fitFrame(app,st,hash,c).usable,false);
  c.reviewed=true;
  for(const p of c.samples){p.x*=1.5;p.z*=1.5;}
  assert.equal(fitFrame(app,st,hash,c).usable,false);
});
test('reject missing controls and collinear controls',()=>{
  let c=controls();c.samples.pop();
  assert.throws(()=>fitFrame(app,st,hash,c));
  c=controls();c.samples[2].x=5;c.samples[2].z=0;
  assert.throws(()=>fitFrame(app,st,hash,c));
});
test('step is clocked, incompatible level is not a teleport; stairs can be followed',()=>{
  const mock={data:{count:1,station:st.id},blockers:new Set(),floor:i=>i?'B2':'B1',
    xyz:()=>[0,0,0],walk(w,dx){return {...w,i:1,point:[w.point[0]+dx,0,0]}}};
  const unit=cellSurface({stationFloorLabel:(s,f)=>f},mock,0);
  const track=new MapDisplay(model,unit,0);
  function run(i,floor,x,sensor=i*500){
    return track.step({station:st.id,ms:i*500,sensorMs:sensor,base:[x,0,floor],delta:[0,0],
      reference:floor,grid:i%2?null:{tick:i,candidates:[]}});
  }
  assert.throws(()=>run(0,-1,0,20));
  assert.equal(run(0,-1,0).status,'level_pending');
  assert.equal(run(1,-1,.5).status,'level_pending');
  assert.equal(unit.point[0],.5);
  assert.equal(run(2,-2,1).status,'mapped');
  assert.throws(()=>run(2,-2,2));
  assert.equal(run(3,-4,5).status,'level_pending');
  assert.equal(unit.point[0],1);
  assert.equal(run(4,-2,2,null).status,'missing');
  assert.equal(run(5,-2,2,1500).status,'missing');
  assert(Number.isNaN(levelCode('mezzanine')));
  assert.equal(levelCode('1F'),1);
  assert.equal(levelCode('G'),0);
});
