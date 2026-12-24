import test from 'node:test'
import assert from 'node:assert/strict'
import {Tracker} from './gate.mjs'

function weights(bias=.2, trees=[]) {
  return {threshold:.05,model:{format:1,variant:'radio_gate',width:64,bias,
    trees:[...trees,...Array.from({length:80-trees.length},()=>[0])]}}
}

function frame(i) {
  return {t:i/2,v:[.5,0],base:[i/2,0,1],target:[i/2+.6,0],score:.125,pulse:[false,false]}
}

function run(tr,n) {
  return Array.from({length:n},(_,i)=>tr.push(frame(i)))
}

test('magnetic screen moves first, joint correction starts only after 10 ticks', () => {
  const rows=run(new Tracker(weights()),13)
  assert.deepEqual(rows[0].point,[0,0,1])
  assert.equal(rows[0].stable,false)
  assert.equal(rows[1].stable,true)
  assert.deepEqual(rows[1].screen,[.7,0,1])
  assert.deepEqual(rows[1].point,[.5,0,1])
  assert.equal(rows[9].accepted,true)
  assert.equal(rows[9].enabled,false)
  assert.deepEqual(rows[9].point,[4.5,0,1])
  assert.equal(rows[10].enabled,true)
  assert.deepEqual(rows[10].point,[5.2,0,1])
  assert.ok(Math.abs(rows[12].point[0]-6.6)<.001)
})

test('radio affects the blending decision, without replacing the forecast', () => {
  for (const pulse of [[true,false],[false,true],[true,true]]) {
    const tr=new Tracker(weights())
    const previous=run(tr,14).at(-1)
    const row=tr.push({...frame(14),pulse})
    assert.equal(row.gain,.2)
    assert.equal(row.age,0)
    assert.equal(row.weight,0)
    assert.equal(row.enabled,false)
    assert.ok(Math.abs(row.point[0]-previous.point[0]-.3)<1e-10)
    const next=tr.push(frame(15))
    assert.equal(next.age,.5)
    assert.ok(Math.abs(next.weight-.1)<1e-10)
    assert.equal(tr.features[2],1)
  }
})

test('strict score and gate boundaries, target agreement and invalid proposals', () => {
  const tr=new Tracker(weights(.05))
  assert.equal(run(tr,12).at(-1).accepted,false)
  assert.equal(tr.push({...frame(12),score:.02}).stable,false)
  assert.equal(tr.push(frame(13)).stable,false)
  assert.equal(tr.push({...frame(14),target:[35,0]}).stable,false)
  assert.equal(tr.push({...frame(15),target:null,score:null}).stable,false)
  assert.equal(tr.features[5],0)
  assert.equal(tr.features[6],0)
  assert.equal(tr.push({...frame(16),target:null,score:-Infinity}).stable,false)
  assert.equal(run(new Tracker(weights(3),2),15).at(-1).enabled,false)
})

test('missing base and floor changes reset features, but maintain the display speed cap', () => {
  const tr=new Tracker(weights())
  tr.push(frame(0))
  assert.equal(tr.push({...frame(1),base:[NaN,NaN,NaN]}).point,null)
  assert.equal(tr.features[5],0)
  assert.equal(tr.push({...frame(2),base:null}).screen,null)
  const first=tr.push({...frame(3),base:[10,0,2]})
  assert.equal(first.begin,3)
  assert.equal(first.stable,false)
  assert.deepEqual(first.screen,[4.5,0,2])
  assert.deepEqual(first.point,[4.5,0,2])
  const next=tr.push({...frame(4),base:[10,0,3]})
  assert.equal(next.begin,4)
  assert.equal(next.stable,false)
  assert.equal(tr.features[8],100)
  assert.deepEqual(next.point,[6,0,3])
})

test('time discontinuities restart both histories, storey alone retains reception', () => {
  const tr=new Tracker(weights())
  run(tr,12)
  tr.push({...frame(12),pulse:[true,false]})
  const floor=tr.push({...frame(13),base:[6.5,0,2]})
  assert.equal(floor.begin,13)
  assert.equal(floor.age,.5)
  assert.ok(floor.scale>0)
  const gap=tr.push(frame(17))
  assert.equal(gap.begin,14)
  assert.equal(gap.age,20)
  assert.equal(gap.scale,0)
  assert.equal(tr.features[4],0)
  assert.equal(tr.features[8],100)
  assert.equal(tr.features[16],0)
  assert.equal(tr.features[18],1)
  assert.equal(tr.features[19],0)
})

test('stationary base does not drift toward a repeated target', () => {
  const tr=new Tracker(weights())
  for(let i=0;i<100;i++) {
    const out=tr.push({...frame(i),base:[4,0,1],target:[7,0],v:[0,0]})
    assert.deepEqual(out.point,[4,0,1])
    assert.deepEqual(out.screen,[4,0,1])
  }
})

test('64 features, saturating age and event versus displacement window boundaries', () => {
  const tr=new Tracker(weights())
  assert.equal(tr.features,null)
  run(tr,100)
  const x=tr.features
  assert.equal(x.length,64)
  assert.equal(x[4],60)
  assert.equal(x[8],0)
  for (const [j,lag] of [2,6,12,24].entries()) {
    const k=16+12*j
    assert.deepEqual([...x.slice(k,k+5)],[lag,lag*.125,lag,lag*.5,lag*.5])
    assert.equal(x[k+6],lag*.5)
    assert.equal(x[k+7],0)
  }
  // The event at the start leaves the 24-event window when it is 24 ticks old.
  const cut=new Tracker(weights())
  cut.push({...frame(0),score:null,target:null})
  for(let i=1;i<24;i++) cut.push(frame(i))
  assert.equal(cut.features[54],23)
  cut.push(frame(24))
  assert.equal(cut.features[54],24)
})

test('tree traversal compares float32 features with double precision thresholds', () => {
  const doc=weights(0,[[[6,.1,1,2],-.1,.2]])
  const tr=new Tracker(doc)
  doc.model.trees[0][1]=999
  doc.model.trees[0][2]=999
  // Float32(.1) is greater than the double split.
  assert.equal(tr.push({...frame(0),score:.1}).gain,.2)
  assert.equal(tr.push({...frame(1),score:.09}).gain,-.1)
})

test('reject malformed models and frames before consuming their ticks', () => {
  assert.throws(()=>new Tracker(weights(NaN)))
  assert.throws(()=>new Tracker(weights(0,[[[64,0,1,2],0,1]])))
  assert.throws(()=>new Tracker(weights(0,[[[2,0,1,0],0]])))
  const tr=new Tracker(weights())
  tr.push(frame(0))
  for(const bad of [{base:[1,null,1]},{base:[NaN,1,NaN]},{v:[0,NaN]},
    {score:Infinity},{target:null},{pulse:[0,true]},{t:0}])
    assert.throws(()=>tr.push({...frame(1),...bad}))
  assert.deepEqual(tr.push(frame(1)),run(new Tracker(weights()),2)[1])
})

test('unmodified source frames and returned objects cannot change the next result', () => {
  const tr=new Tracker(weights())
  const expected=run(new Tracker(weights()),150)
  for (let i=0;i<expected.length;i++) {
    const f=frame(i)
    const result=tr.push(f)
    assert.deepEqual(result,expected[i])
    result.point[0]=result.screen[0]=2000
    tr.features.fill(0)
    f.base[0]=f.v[0]=f.target[0]=999
  }
})
