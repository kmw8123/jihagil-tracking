import test from 'node:test'
import assert from 'node:assert/strict'
import {Tracker} from './stream.mjs'

// Synthetic trees and frames only. Never read weights, recordings or caches.
function bank(bias=.1, trees=[]) {
  return {mode:'research', threshold:.05, model:{format:1,variant:'coast',width:86,bias,
    trees:[...trees,...Array.from({length:80-trees.length},()=>[0])]}}
}

function frame(i, level=1) {
  const old = [.5*i,0,level]
  return {t:500+.5*i, old, s:old.slice(), view:old.slice(), v:[1,0], z:null, score:null}
}

function replay(tracker,n,start=0) {
  return Array.from({length:n},(_,k)=>tracker.push(frame(start+k)))
}

test('half displacement, exact index, strict threshold and consecutive confirmation', () => {
  const series = replay(new Tracker(bank()),6)
  assert.deepEqual(series[0],{point:[0,0,1],goal:null,score:null,index:null})
  assert.equal(series[1].index,null)
  assert.deepEqual(series[2],{point:[1,0,1],goal:[1.5,0],score:.1,index:0})
  assert.deepEqual(series[3].goal,[2,0])
  assert.equal(series[3].point[0],1.675)
  assert.equal(series[4].point[0],2.35)
  assert.deepEqual(series[5].goal,[3,0])
  assert.deepEqual(replay(new Tracker(bank(.05)),10).at(-1).point,[4.5,0,1])
  assert.deepEqual(replay(new Tracker(bank(-.1)),5).at(-1),
    {point:[2,0,1],goal:[2.5,0],score:-.1,index:0})
})

test('distance bounds, tie order and full displacement', () => {
  const doc = bank(0,[[[1,.75,1,2],.1,.2]])
  doc.mode='phone'
  const pick = dx => {
    const tracker = new Tracker(doc)
    // Start with zero so two .1 increments land exactly on the .2 cutoff.
    return [0,1,2].map(i=>tracker.push({...frame(i),old:[0,0,1],v:[i ? dx : 0,0]})).at(-1)
  }
  assert.equal(pick(.1).index,null)
  assert.equal(pick(.11).index,7)
  assert.deepEqual(pick(16),{point:[0,0,1],goal:[32,0],score:.2,index:7})
  assert.equal(pick(16.25).index,0)
  assert.equal(pick(33).index,null)
})

test('a reset breaks evidence even if the floor matches again', () => {
  for (const changed of [{s:null},{v:null},{old:null},{s:[1,0,22]}]) {
    const tr = new Tracker(bank())
    replay(tr,10)
    const row = tr.push({...frame(10),...changed})
    assert.equal(row.goal,null)
    assert.deepEqual(row.point,changed.old===null ? null : [5,0,1])
    const next = replay(tr,3,11)
    assert.deepEqual(next.map(x=>x.index),[null,null,0])
  }
  const tr = new Tracker(bank())
  replay(tr,8)
  assert.equal(tr.push(frame(8,2)).score,null)
  assert.equal(tr.push(frame(9,1)).score,null)
  assert.equal(tr.push(frame(10)).score,null)
  assert.equal(tr.push({...frame(11),view:null}).index,0)
  assert.equal(tr.push(frame(18)).score,null)
  assert.equal(tr.push(frame(19)).score,null)
  assert.equal(tr.push(frame(20)).index,0)
})

test('hold mode bypasses speed limiting while ranking still runs', () => {
  const tr = new Tracker(bank()), hold = new Tracker(bank(),2)
  for (const a of [tr,hold]) {
    a.push(frame(0))
    a.push({...frame(1),old:null})
  }
  const jump = {...frame(2,2),old:[6,0,2]}
  assert.deepEqual(tr.push(jump).point,[3,0,2])
  assert.deepEqual(hold.push(jump).point,[6,0,2])
  hold.push(frame(3,2))
  assert.equal(hold.push(frame(4,2)).index,0)
})

test('odd tick after floor transition cannot reuse the previous grid', () => {
  const tr = new Tracker(bank(0,[[[78,.5,1,2],.1,.2]]))
  const result = []
  for (let i=0;i<10;i++) {
    const f = frame(i,i<3 ? 1 : 2)
    if (!(i%2)) {
      f.z = Array(8).fill(null)
      f.score = Array(8).fill(null)
      f.z[0] = f.old.slice(0,2)
      f.score[0] = .9
    }
    result.push(tr.push(f).score)
  }
  assert.deepEqual(result.slice(0,7),[null,null,.2,null,null,.1,.2])
})

test('history remains bounded in time, age saturates at 128 ticks', () => {
  const doc = bank(0,[[[0,31,1,2],-1,[65,7,3,4],0,1],[[10,128,1,2],0,9]])
  const r = replay(new Tracker(doc),300)
  assert.equal(r[63].score,-1)
  assert.equal(r[64].score,0)
  assert.equal(r[72].score,1)
  assert.equal(r[299].score,1)
  assert.equal(r[299].index,6)
  assert.deepEqual(r[299].goal,[.5*299+16,0])
})

// Python model.features on the generated 74-tick walk below. Column 6 is
// half of the 32 s displacement. Both current and anchor ticks are odd.
const expected = [
  32,.5,38.4150543,38.000206,.98920089,40.5936661,33.1606522,31.8671875,
  24.1677074,14.6468849,73,7.32344246,7.06883526,1.91425776,1.25,.99752748,
  .753285408,6.6314826,-6.07130766,2.66754317,1.25,.99752748,.753285408,
  2.01556444,2.00081158,.243419737,2.01556444,2.00081158,.243419737,
  1,7.39192963,.441941738,1,6.11670351,1.50519931,1,5.93256378,1.39754248,
  1,3.98091149,3.4032383,1,1.99413204,5.445755,1,1.99413204,9.25,
  1,7.32344246,14.6468849,2,1.06433666,1.06800044,.441941738,-.0554725453,
  8,4.75,3.38424659,1.39754248,1.39214754,2,1.07891726,1.06800044,.565961599,
  -.0885427147,8,4.7536993,3.38424659,1.37641966,1.34254229,1,4.5,.708250701,
  .00775154354,-.700499117,.933487117,.459517568,-.473969549,1,4.5,.699657619,
  .00236624596,-.697291374,.93108356,.227829799,-.703253746
]

function walk(i) {
  const x=.375*i+(i%5)/8, y=-.0625*i+(i%7)/4
  const z=i%2 ? null : Array.from({length:8},(_,g)=>[x+.5*g-2,y+1-.25*g])
  return {t:i*.5,old:[x,y,0],s:[x+1,y-.75,0],view:[x+2,y+.25,0],
    v:[.5+(i%4)*.0625,.125-(i%5)*.0625],z,score:z?.map((_,g)=>(g+1)/8) ?? null}
}

test('86 features agree with the Python batch fixture through synthetic split probes', () => {
  assert.equal(expected.length,86)
  for (const start of [0,43]) {
    const trees = [[[0,31,1,2],-100,[1,.75,3,4],0,-100]]
    for (let i=start;i<start+43;i++) {
      const a=Math.fround(expected[i])
      trees.push([[i,a-1e-7,1,2],0,[i,a,3,4],1,0])
    }
    const tracker = new Tracker(bank(0,trees))
    const result = Array.from({length:74},(_,i)=>tracker.push(walk(i))).at(-1)
    assert.equal(result.index,6)
    assert.equal(result.score,43)
  }
})

test('no borrowed mutable state or future data', () => {
  const doc=bank()
  const tr=new Tracker(doc)
  doc.model.trees[0][0]=999
  const baseline=replay(new Tracker(bank()),100)
  for (let i=0;i<100;i++) {
    const f=frame(i)
    const out=tr.push(f)
    assert.deepEqual(out,baseline[i])
    out.point[0]=100
    if(out.goal) out.goal[0]=100
    f.old[0]=100
    f.v[0]=100
  }
})

test('malformed data does not advance the clock', () => {
  assert.throws(()=>new Tracker(bank(NaN)))
  assert.throws(()=>new Tracker(bank(0,[[[86,0,1,2],0,1]])))
  assert.throws(()=>new Tracker(bank(0,[[[0,0,1,0],0]])))
  assert.throws(()=>new Tracker(bank(),NaN))
  const tr=new Tracker(bank())
  tr.push(frame(0))
  assert.throws(()=>tr.push(frame(0)))
  assert.throws(()=>tr.push({...frame(1),old:[1,2]}))
  assert.throws(()=>tr.push({...frame(1),s:['bad',1,1]}))
  assert.throws(()=>tr.push({...frame(1),z:Array(8).fill(null),score:Array(8).fill(null)}))
  tr.push(frame(1))
  assert.throws(()=>tr.push({...frame(2),z:[],score:[]}))
  assert.equal(tr.push(frame(2)).index,0)
})
