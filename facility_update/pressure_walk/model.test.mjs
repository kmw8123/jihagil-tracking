import assert from 'node:assert/strict'
import test from 'node:test'
import {slice} from './run.mjs'
import {change,fast} from './model.mjs'
import {passage} from '../joint_passage/model.mjs'

test('pressure enters through a single window and never changes distance or adds labels',()=>{
  const raw=Array.from({length:4},(_,i)=>({ms:500*i,delta:[.5,0],pressure:1000,floor:-3}))
  const series=[1.1,1.02,1,.99,.98],a=slice(raw,series,1,712)
  assert.equal(a.clean[0].pressure,1000)
  for(const [i,x] of a.clean.entries()){
    assert.deepEqual(x.delta,raw[i].delta)
    assert.equal(x.pressure,1000*(series[i+1]/1.02))
    assert.equal(a.noisy[i].pressure,x.pressure)
    assert.equal(x.floor,undefined)
  }
  assert.throws(()=>slice(raw,series.slice(0,3),0,712))
})
test('a pressure impulse or offset beyond the guard cannot force a new reference',()=>{
  assert.equal(change([.5,.5,.5],.42,0),.1)
  assert.equal(change([-.5,-.5,-.5],.42,0),-.1)
  for(const a of [[.5,.5],[0,.5,0],[2,2,2],[0,NaN,0]])assert.equal(change(a,.42,0),0)
})
test('no offset when walking directly into an accessible lift shaft',()=>{
  const a={id:1,point:[0,0,0],floor:1,paid:true},b={...a,id:2,point:[3.9,0,0]}
  const e={id:1,kind:'walk',len:3.9,axis:[1,0],a,b}
  const lift={kind:'elevator',id:2}
  const graph={at:()=>[a],next:v=>v===a?[e]:v===b?[lift]:[]}
  const input={graph,origin:a,prior:{angle_rad:.25,speed_log:.1}}
  const f=fast(input,.42),g=passage(input)
  for(let i=0;i<6;i++){
    const q={ms:500*i,delta:[.5,0],pressure:1000*Math.exp(-i*.04/8434.5)}
    assert.deepEqual(f.step(q),g.step(q))
  }
  assert.equal(f.diag.changes,0)
})
