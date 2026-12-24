import test from 'node:test'
import assert from 'node:assert/strict'
import {GridInputs,TemporalGrid} from './stream.mjs'

function frame(tick,candidates=[],extra={}) {
  const grid=tick%2 ? undefined : {tick,candidates}
  return {tick,base:[0,0,-1],delta:[0,0],reference:-1,grid,...extra}
}
const f=(r,proposal,time,channel)=>r.x[(proposal*16+time)*28+channel]
const close=(x,y)=>assert.ok(Math.abs(x-y)<1e-6)

test('stable ties, clipped strength and missing rows',()=>{
  const r=new GridInputs().step(frame(0,[[9,1,.7],[3,2,1],[4,5,2],[5,3,.7],
    [10,2,-.2],[NaN,2,1],[3,2,NaN],[0,0,.2]]))
  assert.deepEqual(Array.from(r.loc.slice(0,8)),[3,2,4,5,9,1,5,3])
  assert.deepEqual(Array.from(r.valid.slice(0,8)),[1,1,1,1,0,0,0,0])
  assert.equal(f(r,0,0,14),1)
  assert.equal(f(r,0,0,15),0)
  assert.equal(f(r,0,0,27),1)
  assert.equal(f(r,0,1,27),0)
})

test('both distance exclusions and the 3 m / 5 m tolerances',()=>{
  const m=1e-8
  const r=new GridInputs().step(frame(0,[[.35+m,0,1],[.35+m*2,0,1],[65-m,0,1],[65-2*m,0,1]]))
  assert.deepEqual(Array.from(r.valid.slice(0,4)),[0,1,0,1])
  for(const [distance,gap,rival] of [[3+m,1,0],[3+2*m,0,0],[5+m,0,0],[5+2*m,0,1]]) {
    const a=new GridInputs().step(frame(0,[[distance,0,1]]))
    assert.equal(f(a,0,0,26),gap)
    assert.equal(f(a,0,0,4),rival)
  }
})

test('supported frame with empty lattice differs from a missing frame',()=>{
  const q=new GridInputs()
  const observed=q.step(frame(0))
  assert.equal(f(observed,0,0,27),1)
  assert.equal(f(observed,0,0,24),0)
  assert.ok(!observed.valid.some(Boolean))
  assert.equal(q.step(frame(1)),null)
  const invalid=q.step(frame(2,[],{base:[NaN,NaN,NaN]}))
  assert.ok(!invalid.x.some(Boolean) && !invalid.valid.some(Boolean))
})

test('history is newest first and retains 16 grid instants only',()=>{
  const q=new GridInputs()
  let r
  for(let tick=0;tick<=32;tick++) r=q.step(frame(tick,[[1+tick/2,0,1]]))
  assert.equal(r.loc[0],17)
  assert.deepEqual(Array.from(r.loc.slice(16,22)),[16,0,12,0,7,0])
  assert.equal(f(r,0,15,27),1)
  assert.equal(f(r,0,15,25),0)
})

test('historical candidates are propagated across both half-second steps',()=>{
  const q=new GridInputs()
  const a=[2,0,1], p=[0,0,-1]
  q.step(frame(0,[a],{base:p,delta:[1,0]}))
  a[0]=100
  p[0]=100
  q.step(frame(1,[],{delta:[1,0]}))
  const r=q.step(frame(2,[],{base:[2,0,-1],delta:[1,0]}))
  close(r.loc[16],4)
  close(f(r,8,1,18),0)
  close(f(r,8,1,20),.4)
  close(f(r,8,1,22),2/6)
  close(f(r,8,1,23),2/6)
  close(f(r,8,1,1),1)
  assert.equal(f(r,8,1,25),1)
})

test('kernel centroid discounts stale evidence',()=>{
  const q=new GridInputs()
  q.step(frame(0,[[7,0,.5]]))
  q.step(frame(1))
  const r=q.step(frame(2,[[4,0,1]]))
  const w=.25*.93/2
  close(r.loc[22],(4+7*w)/(1+w))
  close(r.loc[24],r.loc[22])
})

test('invalid motion, level disagreement or floor change discard older grids',()=>{
  for (const reset of [{delta:[NaN,0]},{reference:-2},{base:[0,0,0],reference:0},{base:[NaN,0,-1]}]) {
    const q=new GridInputs()
    q.step(frame(0,[[2,0,1]]))
    q.step(frame(1,[],reset))
    const r=q.step(frame(2,[[3,0,1]]))
    assert.equal(r.valid[0],1)
    assert.equal(r.valid[8],0)
    assert.equal(f(r,0,1,27),0)
  }
})

test('odd packets, stale grids and malformed data are atomic errors',()=>{
  const q=new GridInputs()
  for(const bad of [frame(1),frame(0,[],{grid:null}),frame(0,[],{grid:{tick:2,candidates:[]}}),
                    frame(0,Array(9).fill([0,0,1])),frame(0,[[1,2]]),
                    frame(0,[],{base:['0',1,0]})]) {
    assert.throws(()=>q.step(bad),RangeError)
  }
  q.step(frame(0,[[1,0,.5]]))
  assert.throws(()=>q.step(frame(0)))
  assert.throws(()=>q.step(frame(1,[],{grid:{tick:1,candidates:[]}})))
  assert.equal(q.step(frame(1)),null)
  assert.equal(q.step(frame(2)).valid[8],1)
})

test('same trajectory after translation and rotation preserves 3 m and 5 m evidence',()=>{
  const a=new GridInputs(), b=new GridInputs()
  const angle=.471
  const c=Math.cos(angle), s=Math.sin(angle)
  const turn=(x,y)=>[c*x-s*y,s*x+c*y]
  const place=(x,y)=>{
    const [u,v]=turn(x,y)
    return [u+1734,v-918]
  }
  for(let i=0;i<37;i++){
    const x=.375*i, y=.125*i
    const grid=[[x+.35,y,.93],[x+3,y,.91],[x+5,y,.9],[x+65,y,.89],[x,y-3,.87],[x,y+5,.84]]
    const other=grid.map(([u,v,q])=>[...place(u,v),q])
    const reference=a.step(frame(i,grid,{base:[x,y,-1],delta:[.375,.125]}))
    const rotated=b.step(frame(i,other,{base:[...place(x,y),-1],delta:turn(.375,.125)}))
    if(!reference) continue
    assert.deepEqual(rotated.valid,reference.valid)
    for(let k=0;k<reference.x.length;k++) {
      const col=k%28
      if(col===4 || col===5 || col>=24) assert.equal(rotated.x[k],reference.x[k])
      else close(rotated.x[k],reference.x[k])
    }
  }
})

test('end-to-end temporal inference consumes only raw grid evidence',()=>{
  const layers=[[56,16],[32,16],[32,16],[32,24],[24,3]]
  const model=layers.map(([a,b])=>[Array.from({length:a},()=>Array(b).fill(0)),Array(b).fill(0)])
  model[4][1][0]=.75
  const live=new TemporalGrid({kind:'time',model})
  for(let tick=0;tick<8;tick++){
    const out=live.step(frame(tick,[[5,0,1]]))
    assert.equal(out.active,tick>=4)
    assert.equal(out.position[2],-1)
    if(tick%2) assert.equal(out.evidence,null)
    else assert.equal(out.decision.index,0)
    if(tick===4) close(out.position[0],.85)
  }
})
