import assert from 'node:assert/strict'
import test from 'node:test'
import {consistent,entrance,source} from './model.mjs'
import {checkMotion} from './measure.mjs'

const prior={angle_rad:.25,speed_log:.1}
const l={kind:'stairs',from:{point:[0,3,0],floor:'2F',paid:false},
  to:{point:[10,0,0],floor:'1F',paid:false},eligible:true,directionKnown:true,id:'s',directionId:'down'}
const p={w:{point:[-1,3,0],i:0,paid:-1},cost:0,length:100,level:'2F',events:[],key:''}
const obs=Array.from({length:3},()=>({delta:[.75,0]}))
const h=[2.78,2.55,2.32]
const grid={pitch:.15,level:()=>'2F',progress:()=>null,walk:(w,x,z)=>({...w,i:w.i+1,
  point:[w.point[0]+x,3,w.point[2]+z]})}
const probe=()=>({paid:false,crossings:0,point:l.from.point})
const env={map:{links:[l]},probe,prior,grid}
const request=beam=>h.map((y,i)=>({before:{events:0,h:[3],origin:3,ref:1000,beam},
  s:{delta:obs[i].delta,pressure:1000*Math.exp((3-y)/8434.5)},raw:{pending:true}}))
test('A nearby flight alone is insufficient, motion, pressure and grade must agree',()=>{
  assert.ok(consistent(l,obs,prior,h))
  for(const a of [[3,3,3],[3.1,3.4,3.6],[2.7,2.65,2.9],[3,NaN,2.3],[2.1,2,1.2]])
    assert.ok(!consistent(l,obs,prior,a))
  for(const delta of [[0,0],[0,1],[-.75,0],[.5,.7]])
    assert.ok(!consistent(l,Array(3).fill({delta}),prior,h))
  assert.ok(!consistent(l,[obs[0],{delta:[-.1,0]},obs[2]],prior,h))
})
test('A comparison candidate can approach only through empty legal floor',()=>{
  const r=entrance(grid,probe,p,l,prior)
  assert.ok(Math.abs(r.w.point[0])<1e-6)
  assert.equal(r.d,1)
  for(const bad of [()=>null,()=>({...probe(),paid:true}),()=>({...probe(),crossings:1})])
    assert.equal(entrance(grid,bad,p,l,prior),undefined)
  for(const g of [{...grid,walk:w=>w},{...grid,level:()=>1},{...grid,progress:()=>.3}])
    assert.equal(entrance(g,probe,p,l,prior),undefined)
  for(const change of [{length:1},{gate:true},{ride:true},{hold:true},{transit:true},
      {openFlight:true},{arrivalMark:true},{level:'1F'},{w:{...p.w,paid:1}},
      {w:{...p.w,point:[-5.01,3,0]},length:10000}])
    assert.equal(entrance(grid,probe,{...p,...change},l,prior),undefined)
})
test('Unverified, ambiguous, underweight or competing sources are rejected before replay',()=>{
  for(const links of [[l,l],[{...l,eligible:false}],[{...l,directionKnown:false}],[l,{...l,kind:'escalator'}]])
    assert.equal(source(request([p]),{...env,map:{links}}),undefined)
  assert.equal(source(request([p,{...p,gate:true}]),env),undefined)
  assert.equal(source(request([p,{...p,key:'paid'}]),env),undefined)
})
test('Display discontinuity audit cannot bridge a pending estimate',()=>{
  const a={point:[0,3,0],floor:2},b={point:[2,3,0],floor:2}
  assert.deepEqual(checkMotion([a,b]),{over1_5:1,peak:2})
  assert.deepEqual(checkMotion([a,{pending:true},b]),{over1_5:0,peak:0})
})
