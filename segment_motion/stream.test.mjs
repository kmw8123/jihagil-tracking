import assert from 'node:assert/strict';
import test from 'node:test';
import {Tracker} from './stream.mjs';

const zeros = n => Array(n).fill(0);
const matrix = (n,m) => Array.from({length:n}, () => zeros(m));
const tanh2 = x => Math.tanh(Math.tanh(x));
const close = (a,b) => assert.ok(Math.abs(a-b) < 1e-12, `${a} differs from ${b}`);

// Select a single feature of a synthetic network. All other units are silent.
function model(index = 0, output = 0, gain = 1) {
  const p = {
    mean: zeros(82), scale: Array(82).fill(1),
    w0: matrix(82,40), b0: zeros(40),
    w1: matrix(40,20), b1: zeros(20),
    w2: matrix(20,2), b2: zeros(2)
  };
  p.w0[index][0] = gain;
  p.w1[0][0] = 1;
  p.w2[0][output] = 1;
  return {format:1, params:p};
}

function tick(tr,i,pos,step=[.4,0],s=pos) {
  return tr.update(s,pos,step,i%2 ? null : matrix(8,2),i%2 ? null : zeros(8));
}

test('uses partial history, the requested strength and three residuals', () => {
  const tr = new Tracker(model(),'research',.6);
  const phone = new Tracker(model(),'phone',1);
  for (let i=0; i<7; i++) {
    const p = [.4*i,3,1];
    const r = tick(tr,i,p);
    close(r[0],p[0] + .6*tanh2(1)*Math.min(3,Math.max(0,i-1))/3);
    assert.deepEqual(r.slice(1),[3,1]);
    assert.deepEqual(tick(phone,i,p),p);
  }
});

test('uses the side residual in the heading frame and cancels a constant side bias', () => {
  const data = model(3,1);
  data.params.b2[1] = 4;
  for (const sign of [-1,1]) {
    const tr = new Tracker(data,'phone',1);
    for (let i=0; i<=5; i++) {
      const p = [1,.4*i,0];
      const result = tick(tr,i,p,[0,.4],[1-sign,p[1],0]);
      close(result[0],1-sign*tanh2(1)*Math.min(3,Math.max(0,i-1))/3);
      close(result[1],p[1]);
    }
  }
});

test('a missing fix resets evidence while its duration counts towards speed', () => {
  const tr = new Tracker(model(),'research',1);
  tick(tr,0,[0,0,0]);
  tick(tr,1,[.4,0,0]);
  const last = tick(tr,2,[.8,0,0]);
  assert.equal(tick(tr,3,null,null),null);
  assert.equal(tr.size,0);
  const next = tick(tr,4,[40,0,1]);
  close(next[0],last[0]+3);
  assert.equal(next[2],1);
  next[0] = 99;
  close(tick(tr,5,[40,0,1])[0],last[0]+4.5);
  assert.equal(tr.size,2);
});

test('reset on a floor switch, missing velocity or disagreeing input floors', () => {
  const tr = new Tracker(model(),'research',1);
  for (let i=0; i<4; i++) tick(tr,i,[.4*i,0,1]);
  assert.deepEqual(tick(tr,4,[1.6,0,2]),[1.6,0,2]);
  assert.equal(tr.size,1);
  assert.deepEqual(tick(tr,5,[2,0,2]),[2,0,2]);
  assert.ok(tick(tr,6,[2.4,0,2])[0]>2.4);
  assert.deepEqual(tick(tr,7,[2.8,0,2],null),[2.8,0,2]);
  assert.deepEqual(tick(tr,8,[3.2,0,2],[.4,0],[3.2,0,1]),[3.2,0,2]);
  assert.deepEqual(tick(tr,9,[3.6,0,2]),[3.6,0,2]);
  assert.equal(tr.size,1);
});

test('transport the selected proposal by past displacement at all three lags', () => {
  for (const [feature,lag] of [[64,0],[71,2],[78,5]]) {
    const tr = new Tracker(model(feature),'research',1);
    const trigger = Math.max(2,2*lag);
    for (let i=0; i<=trigger+1; i++) {
      const p = [.5*i,0,0];
      const z = matrix(8,2), q = zeros(8);
      z[2] = [p[0]+1,0];
      q[2] = 1;
      const y = tr.update(p,p,[.5,0],i%2 ? null : z,i%2 ? null : q);
      z[2][0] = -10;
      q[2] = 0;
      close(y[0],p[0]+Math.max(0,i-trigger+1)*tanh2(1)/3);
    }
  }
});

test('bound memory to 33 ticks while age is capped at 20 seconds', () => {
  const data = model(1);
  data.params.scale[1] = 20;
  const tr = new Tracker(data,'phone',1);
  for (let i=0; i<160; i++) {
    const pos = [.4*i,0,1];
    const y = tick(tr,i,pos,[0,0]); // Use the display as a heading fallback.
    if (i>=42) close(y[0],pos[0]+tanh2(1));
    assert.equal(tr.size,Math.min(33,i+1));
  }
});

test('cap displacement, adjustment speed and total correction', () => {
  const data = model();
  data.params.b2[0] = 100;
  const tr = new Tracker(data,'phone',1);
  for (let i=0; i<32; i++) {
    const p = [.4*i,0,0];
    const result = tick(tr,i,p);
    close(result[0]-p[0],Math.min(6,.65*Math.max(0,i-1)));
  }
});

test('invalid input leaves the proposal clock and previous estimates intact', () => {
  const data = model();
  assert.throws(() => new Tracker(data,'other',1));
  for (const strength of [null,undefined,-.1,1.1,NaN]) {
    assert.throws(() => new Tracker(data,'phone',strength));
  }
  const tr = new Tracker(data,'phone',0);
  const p = [1,2,3];
  assert.throws(() => tr.update(p,p,[0,0],null,null));
  assert.throws(() => tr.update(p,p,[0,0],matrix(7,2),zeros(8)));
  assert.throws(() => tick(tr,0,p,[0,NaN]));
  assert.throws(() => tick(tr,0,p,[0,0],null));
  assert.deepEqual(tick(tr,0,p),p);
  assert.throws(() => tick(tr,0,p));
  assert.deepEqual(tick(tr,1,p),p);
  assert.deepEqual(tick(tr,2,[2,2,3]),[2,2,3]);
});
