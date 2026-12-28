import assert from 'node:assert/strict'
import test from 'node:test'
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {extended} from '../maps/pc.mjs'
import {strictPC} from '../strict_probe.mjs'
import {chains} from '../chain_scenes.mjs'
import {inject} from '../challenge.mjs'
import {distance} from '../surface.mjs'
import {observations,regenerate} from './city.mjs'
import {extraChains,gapAudit,gapIds} from './gaps.mjs'

const base = JSON.parse(readFileSync(new URL('./result.json',import.meta.url)))
test('Only the nine empty original station groups are allowed',()=>{
  const empty = Object.keys(base.byStation).filter(id => !Object.keys(base.byStation[id]).length)
  assert.deepEqual([...gapIds].sort(),empty.sort())
  assert.deepEqual(extraChains({station:'st-0222'}),[])
  assert.deepEqual(extraChains({station:gapIds[0]},null,{data:{station:gapIds[1]}}),[])
  assert.deepEqual(extraChains({station:gapIds[0],pinned:false},null,{data:{station:gapIds[0]}}),[])
})

function validateClock(scene,inputs) {
  assert.equal(inputs.length,scene.truth.length)
  for (const [i,q] of inputs.entries()) {
    assert.deepEqual(Object.keys(q).sort(),['delta','ms','pressure'])
    assert.equal(q.ms,i*500)
    assert.ok(q.pressure===null || Number.isFinite(q.pressure))
    assert.ok(q.delta.length===2 && Math.hypot(...q.delta)<=1.5)
    if (scene.truth[i].category==='elevator') assert.equal(Math.hypot(...q.delta),0)
  }
}
function validateScene(s,probe) {
  const [a,b] = s.links
  assert.ok(a.eligible && b.eligible && a.physicalId!==b.physicalId)
  assert.equal(a.kind,'gate')
  assert.equal(a.from.paid,false)
  assert.equal(a.to.paid,true)
  assert.equal(a.to.floor,b.from.floor)
  assert.equal(a.to.paid,b.from.paid)
  assert.deepEqual(s.crossed,s.settled)
  assert.ok(s.crossed[0]>=7 && s.crossed[1]>s.crossed[0])
  assert.equal(s.truth.at(-1).floor,b.to.floor)
  assert.ok(s.truth.every(q=>q.point.length===3 && q.point.every(Number.isFinite)))
  const gate=b.kind==='gate'
  const stop=gate?s.truth.length:s.truth.findIndex(q=>q.category===b.kind)
  const result=probe(s.origin,s.truth.slice(0,stop).map(q=>q.point))
  assert.equal(result.crossings,gate?2:1)
  assert.equal(result.paid,gate?b.to.paid:b.from.paid)
  assert.deepEqual(result.hits.map(h=>h.index),s.crossed.slice(0,result.crossings))
  assert.deepEqual(result.hits.map(h=>h.bankId),s.links.slice(0,result.crossings).map(l=>l.bankId))
  if (!gate) {
    assert.ok(distance(s.truth[stop-1].point,b.from.point)<=.025)
    assert.ok(distance(s.truth[s.crossed[1]].point,b.to.point)<=.025)
    const tail=probe(b.to,s.truth.slice(s.crossed[1]).map(q=>q.point))
    assert.ok(tail && !tail.crossings && tail.paid===b.to.paid)
  }
  for (const k of ['cabin','long','shortGap']) validateClock(s,inject(s,k).observations)
}

// Diagnostic only. Even allowing every one-way edge or fare, B2 must not
// be silently joined through another floor. These paths make no test scenes.
function inspect0158(grid,map,probe) {
  const [a,b] = map.links.filter(l=>l.kind==='gate' && l.eligible && !l.from.paid && l.from.floor==='B2')
  const i=grid.nearest(a.to.point), j=grid.nearest(b.to.point)
  const search=(onlyB2)=>{
    const seen=new Uint8Array(grid.data.count)
    const queue=new Int32Array(grid.data.count)
    let n=1
    queue[0]=i;seen[i]=1
    for(let t=0;t<n;t++){
      const x=queue[t]
      if(x===j)return true
      for(let d=0;d<4;d++) {
        const y=grid.links[4*x+d]
        if(y<0||seen[y]||onlyB2&&grid.floor(y)!=='B2')continue
        seen[y]=1
        queue[n++]=y
      }
    }
    return false
  }
  assert.equal(search(false),true)
  assert.equal(search(true),false)
  assert.equal(probe(a.from,[a.to.point])?.crossings,1)
  assert.equal(probe(a.from,[a.center,a.to.point]),null)
  const start=grid.nearest(a.from.point)
  let w={i:start,point:grid.xyz(start),paid:-1,arrived:false}, worst=0
  for(const p of [a.center,a.to.point]){
    for(let n=Math.ceil(distance(p,w.point)/.25);n>0;n--) {
      const x=(p[0]-w.point[0])/n,z=(p[2]-w.point[2])/n
      const next=grid.walk(w,x,z,Math.hypot(x,z))
      worst=Math.max(worst,Math.hypot(next.point[0]-w.point[0]-x,next.point[2]-w.point[2]-z))
      w=next
    }
  }
  assert.equal(Math.round(worst*1000),30)
}

test('Actual engines, connected fare sides and two separate registered facilities', {
  skip:!process.env.FACILITY_GAPS_REAL
}, async t=>{
  const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
  let visited=0, total=0, covered=0, regenerated=0, same=0
  for(const id of gapIds)for await(const row of extended(root,id,(app,grid,map)=>{
    visited++
    const probe=strictPC(app,grid,map)
    if(id==='st-0158')inspect0158(grid,map,probe)
    const old=chains(map,probe)
    assert.equal(old.filter(s=>s.links[0].physicalId!==s.links[1].physicalId).length,0)
    same+=old.length
    const {cases,rows}=gapAudit(map,probe,grid)
    const data={station:id,sameBank:old.length,gates:rows.length}
    for(const k of ['entry','same','level','spaced','inRange','supported','component','replayed','continuous']) {
      data[k]=rows.reduce((n,a)=>n+Number(a[k]),0)
    }
    data.accepted=cases.length
    data.long=rows.flatMap(r=>r.found).filter(v=>v.beyond42).length
    data.kinds=cases.map(s=>s.links[1].kind)
    data.slow=0;data.fast=0
    const distinct=new Set()
    for(const s of cases) {
      const key=s.links.map(l=>l.physicalId).join('/')
      assert.ok(!distinct.has(key))
      distinct.add(key)
      validateScene(s,probe)
      for(const fast of [false,true]) {
        const other=regenerate(s,probe,fast)
        if(!other)continue
        data[fast?'fast':'slow']++
        regenerated++
        for(const k of fast?['run']:['level','drift','absent']) validateClock(other,observations(other,k))
        if(!fast && s.links[1].kind==='escalator')validateClock(other,observations(other,'stand'))
      }
    }
    if(cases.length){
      covered++
      // Negative control: a legal displacement with the wrong bank cannot
      // be used to certify a path. Do not change the engine itself.
      const wrong=(s,p)=>{
        const q=probe(s,p)
        return q && {...q,hits:q.hits.map(h=>({...h,bankId:null}))}
      }
      assert.equal(extraChains(map,wrong,grid).length,0)
    }
    total+=cases.length
    t.diagnostic(JSON.stringify(data))
  }))assert.equal(row.station,id)
  t.diagnostic(JSON.stringify({visited,covered,same,total,regenerated}))
  assert.deepEqual({visited,covered,same,total,regenerated},{visited:9,covered:6,same:18,total:15,regenerated:30})
})
