import test from 'node:test'
import assert from 'node:assert/strict'
import {entrance,trial} from './model.mjs'
import {history} from '../lift_history/model.mjs'
import {travel} from '../corridor_graph/model.mjs'
import {fare} from './run.mjs'
const a={id:1,floor:0,paid:false,point:[0,0,0]},b={...a,id:2,point:[4,0,0]}
const c={...b,id:3,point:[4,0,5],paid:true}
const before={id:0,axis:[1,0],len:4,kind:'walk',a,b}
const link={kind:'gate',eligible:true,directionKnown:true,bankIndex:0,from:{...b,axis:[0,1]},to:c,center:[4,0,2.5],directionId:'gate'}
const crossing={id:1,axis:[0,1],len:5,kind:'gate',link,a:b,b:c}
const graph={at:()=>[a],next:n=>n===a?[before]:n===b?[crossing]:[]}
const p={floor:0,paid:false,arc:before,s:3.7,since:3.7,cost:0,point:[3.7,0,0],speedSD:.1,queue:[]}
const prior={angle_rad:.25,speed_log:.1}
test('the corner only reaches the near side and the normal travel check owns entry',()=>{
  const [q]=entrance(graph,p,[0,.6],prior)
  assert.equal(q.node,b)
  assert.equal(q.only,crossing)
  assert.equal(q.paid,false)
  assert.ok(q.cost>0&&q.slack>0)
  const next=travel(q,crossing,0,.6)
  assert.equal(next.paid,false)
  assert.equal(next.cross,undefined)
  assert.equal(travel({...next,s:2.4},crossing,2.4,.6).cross.link,link)
})
test('unverified, one-sided and wrong-floor links give no shortcut',()=>{
  const run=l=>entrance({next:()=>[l]},p,[0,.6],prior)
  for(const v of [{eligible:false},{directionKnown:false},{simulationOnly:true},{observationOnly:true},
    {from:c},{to:b}])assert.equal(run({...crossing,link:{...link,...v}}).length,0)
  for(const e of [{a},{b:{...c,paid:false}},{b:{...c,floor:-1}},{kind:'stairs'},{axis:[0,-1]}])
    assert.equal(run({...crossing,...e}).length,0)
})
test('proximity, past events and a turn in the wrong direction are insufficient',()=>{
  for(const q of [{cross:{}},{arrival:{}},{node:b},{paid:true},{s:2.4},{lift:{}},{floor:-1}])
    assert.equal(entrance(graph,{...p,...q},[0,.6],prior).length,0)
  for(const v of [[0,.05],[0,0],[0,-.6],[.6,0],[0,1.4],[.5,.5]])
    assert.equal(entrance(graph,p,v,prior).length,0)
})
test('the first steps, including stopping before the barrier, keep the original membership',()=>{
  const input={graph,prior,origin:a}
  const f=trial(input),r=history(input)
  for(let i=0;i<12;i++){
    const s={ms:500*i,delta:i<6?[.6,0]:[0,0],pressure:1000}
    const out=f.step(s)
    assert.deepEqual(out,r.step(s))
    assert.equal(out.event,null)
    assert.ok(!out.paid)
  }
  assert.equal(f.offered,0)
})
test('omissions are separate from wrong paid status outside 5m',()=>{
  const r={events:[{kind:'gate',sample:0,bankIndex:0}],truth:[c,c,c,c]}
  const v={path:[b,{...c,paid:false},{pending:true},{...b,point:[4,0,-1]}],at:3}
  assert.deepEqual(fare(r,v),{zone:1,zoneNear:2,lag:1,lead:0,zoneRestored:1,missed:1})
})
