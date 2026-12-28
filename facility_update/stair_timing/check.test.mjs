import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {direction,resample,retime,speeds} from './time.mjs'
import {profiles,validate} from './run.mjs'

test('constant horizontal speed follows each bend of an invented test stair',()=>{
  const frames=[[0,0,0],[.5,.5,0],[.5,.5,.5],[1.25,1.25,.5]]
  const r=resample(frames,1)
  assert.equal(r.seconds,1.75)
  assert.equal(r.lag,.25)
  assert.deepEqual(r.samples,[[.5,.5,0],[.5,.5,.5],[1,1,.5],[1.25,1.25,.5]])
  assert.throws(()=>resample([[0,0,0],[0,1,0],[1,2,0]],1))
  assert.throws(()=>resample(frames,0))
})
test('up/down speed, pressure and subsequent markers share one monotonic clock',()=>{
  for(const sign of [-1,1]){
    const a={point:[0,0,0],floor:'A'},b={point:[1,sign,0],floor:'B'}
    const link={from:a,to:b},dir=direction(link)
    assert.equal(dir,sign===1?'up':'down')
    const bar=1000*Math.exp(-sign/8434.5)
    const obs=(i,x,p)=>({ms:i*500,delta:[x,0],pressure:p})
    const row={origin:a,truth:[a,b,b],observations:[obs(0,0,1000),obs(1,1,bar),obs(2,0,bar)],
      events:[{kind:'stairs',link,sample:1},{kind:'gate',sample:2}]}
    const d=retime(row,[{start:0,end:1,link,frames:[a.point,b.point]}],'mean')
    const n=Math.ceil(2/speeds.mean[dir])
    assert.deepEqual(d.events.map(e=>e.sample),[n,n+1])
    assert.equal(d.observations.at(-1).ms,(n+1)*500)
    assert.ok(d.truth.slice(1,n).every(x=>x===null))
    assert.equal(d.truth[n],b)
    assert.equal(d.observations[1].delta[0],speeds.mean[dir]/2)
    assert.ok(Math.abs(d.observations[1].pressure-1000*Math.exp(-sign*speeds.mean[dir]/2/8434.5))<1e-9)
    assert.equal(row.events[0].sample,1)
  }
})
test('paired totals keep pending, wrong and in-flight cases; no field claim',()=>{
  const buf=readFileSync(new URL('summary.json',import.meta.url))
  assert.ok(buf.length<510000)
  const r=JSON.parse(buf)
  assert.equal(r.synthetic,true)
  assert.equal(r.fieldVerified,false)
  assert.equal(r.paths,8)
  assert.equal(r.frames,5340)
  validate(r)
  for(const p of profiles){
    const v=r[p]
    assert.equal(v.turn.all.prematureCue,v.raw.all.prematureCue)
    assert.equal(v.turn.all.delay.s5.same5,v.raw.all.delay.s5.same5)
    assert.equal(v.pairs.ddp_down['s0.5'].gained,0)
    assert.equal(v.pairs.wangsimni_up['s0.5'].gained,0)
    assert.equal(v.pairs.wangsimni_down['s0.5'].gained,p==='original'?8:6)
  }
  assert.equal(r.mode.raw.ddp_down.prematureCue,1)
})
