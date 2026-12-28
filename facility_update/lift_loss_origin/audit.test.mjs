import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import test from 'node:test'
import {ridesOf,approachRecord,walkTo,lastRejection} from './audit.mjs'

const origin={floor:'F',paid:false,point:[0,0,0]}
const mid={...origin,point:[3,0,0]},door={...origin,point:[0,0,1]}
const reverse={kind:'walk',a:mid,b:origin,axis:[-1,0],len:3}
const leg={kind:'walk',a:origin,b:mid,axis:[1,0],len:3,back:reverse}
const link={from:door,directionId:'ride'}
const ride={kind:'elevator',link}
const node={...origin,node:origin,s:0,since:0}
const graph={next:n=>n===door?[ride]:n===mid?[reverse,{kind:'walk',b:door,len:4}]:
  [{kind:'gate',b:door,len:1},leg]}

test('entry and landing remain distinct, adjacent lifts have separate starts',()=>{
  const row={truth:[origin,door,null,null,door,null,mid],events:[
    {kind:'gate',sample:1},{kind:'elevator',sample:4},{kind:'elevator',sample:6}]}
  assert.deepEqual(ridesOf(row).map(q=>[q.start,q.sample]),[[1,4],[4,6]])
})
test('shortest walk is not a straight shortcut through a gate or a different fare zone',()=>{
  assert.equal(walkTo(graph,node,link),7)
  assert.equal(walkTo(graph,{...node,paid:true},link),Infinity)
  assert.equal(walkTo(graph,{...node,cross:{}},link),Infinity)
  assert.equal(walkTo(graph,{...node,arrival:{}},link),Infinity)
  assert.equal(walkTo(graph,{...node,floor:'G'},link),Infinity)
  assert.equal(walkTo(graph,{...node,node:null,arc:leg,s:2},link),5)
  assert.equal(walkTo(graph,node,{...link,directionId:'different'}),Infinity)
})
test('history identifies an earlier supported candidate only when subsequent distance agrees',()=>{
  const g={next:n=>n===door?[ride]:[{kind:'walk',b:door,len:2}]}
  const states=[[node],[node],[{...node,paid:true}]]
  const good=[0,1,1].map(m=>({delta:[m,0]}))
  const bad=[0,0,0].map(m=>({delta:[m,0]}))
  const v=approachRecord(g,states,good,{start:2,link})
  assert.equal(v.history,'within2s')
  assert.equal(v.walk,'unreachable')
  assert.equal(approachRecord(g,states,bad,{start:2,link}).history,'none')
})
test('failed motion distinguishes bearing from distance or height',()=>{
  const check=(delta,h=0,arc=leg)=>lastRejection({next:()=>[arc]},[node],{delta,pressure:1000},[h])
  assert.equal(check([-1,0]),'heading')
  assert.equal(check([1,0],0,{...leg,len:.01}),'distance')
  assert.equal(check([0,0],2),'height')
  assert.equal(check([1,0],2),'height')
  assert.equal(check([2,0]),'invalidInput')
  assert.throws(()=>check([1,0]))
})
test('one origin can explain several failures, but every origin belongs to one section',()=>{
  const {all,before,liftBefore,flatBefore,flat,lift,pairedBefore,uniqueBefore,matched}=
    JSON.parse(readFileSync(new URL('summary.json',import.meta.url)))
  assert.equal(matched.routes,188)
  assert.equal(matched.directions,18)
  assert.equal(all.runs,115)
  assert.equal(before.later,130)
  assert.equal(liftBefore.later+flatBefore.later,before.later)
  assert.equal(liftBefore.runs+flatBefore.runs,before.runs)
  assert.equal(pairedBefore+uniqueBefore,before.runs)
  assert.equal(lift.runs+flat.runs,all.runs)
  assert.equal(Object.entries(all.laterRuns).reduce((n,[k,c])=>n+Number(k)*c,0),before.later)
})
