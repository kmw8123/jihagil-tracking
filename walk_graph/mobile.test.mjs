import assert from 'node:assert/strict';
import test from 'node:test';
import {Reliability,WalkDisplay} from './mobile.mjs';

const row=(level=1)=>({base:[1,2],graph:[9,2],near:[10,2],x:[.7,.05,.2,.6,.7,8],
  y:[.8,.15,.3,.4,.5,9],map:[0,0,0,0,0,0],movement:[.2,0],fresh:false,level});
const model={predict:x=>{assert.equal(x.length,120);return [1,1];}};

test('damaged data are refused before scoring',()=>{
  for (let size of [0,10,1500]) assert.throws(()=>new Reliability(new ArrayBuffer(size)));
});

test('does not reuse stale evidence at a floor change',()=>{
  const stream=new WalkDisplay(model);
  const first=stream.tick(0,row()).position;
  assert.deepEqual(first,[1,2,1]);
  first[0]=99;
  for (let t=.5;t<15;t+=.5) stream.tick(t,row());
  let prev=stream.tick(15,row()).position;
  assert.ok(prev[0]>1);
  const next=stream.tick(15.5,row(0)).position;
  assert.equal(next[2],0);
  assert.ok(Math.abs(next[0]-prev[0])<=1.5);
  assert.equal(stream.tick(16,null),null);
  assert.equal(stream.tick(16.5,row()).position[2],1);
});

test('rejects malformed frames without skipping a tick',()=>{
  const stream=new WalkDisplay(model);
  stream.tick(0,row());
  assert.throws(()=>stream.tick(0,row()));
  assert.throws(()=>stream.tick(1,row()));
  for (const bad of [{level:1.5},{map:[]},{x:[NaN]},{movement:[2,Infinity]},{fresh:1}]) {
    assert.throws(()=>stream.tick(.5,{...row(),...bad}));
  }
  assert.deepEqual(stream.tick(.5,row()).position,[1,2,1]);
});

test('upper speed bound is maintained when the old estimate jumps',()=>{
  const stream=new WalkDisplay(model);
  let point=stream.tick(0,row()).position;
  for (let j=1;j<=140;j++) {
    const p=stream.tick(j/2,{...row(),base:[j%2?80:-60,j*3]}).position;
    assert.ok(Math.hypot(p[0]-point[0],p[1]-point[1])<=1.50000001);
    point=p;
  }
});
