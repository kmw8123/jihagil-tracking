import test from 'node:test'
import assert from 'node:assert/strict'
import {Consensus} from './model.mjs'
import {PauseAware} from './pause.mjs'
import {dense} from './dense.mjs'
const prior={speed_log:.0969,angle_rad:.2548}
const origin={point:[0,0,0],floor:'B1',paid:false}
const a={point:[7,0,0],floor:'B1',paid:false,axis:[1,0]}
const b={point:[9,0,0],floor:'B1',paid:true,axis:[1,0]}
const gate={kind:'gate',from:a,to:b,center:[8,0,0],bankId:'A',eligible:true}
const approach=[0,...Array(19).fill(.4),0,0,0,0]
function engine(id){
  return (start,path)=>{
    const p=path.findIndex(q=>q[0]>=8)
    const paid=start.paid||p>=0
    const crossed=paid!==start.paid
    return {points:path,point:path.at(-1),paid,crossings:+crossed,hits:crossed?[{bankId:id,index:p,point:[8,0,0]}]:[]}
  }
}
function go(tail,Type=PauseAware,id='A'){
  const f=new Type({links:[gate]},origin,prior,engine(id))
  return [...approach,...tail].map((z,i)=>f.step({ms:i*500,pressure:1000,delta:typeof z==='number'?[z,0]:z}))
}
test('A stop by itself does not unlock the gate',()=>{
  for(const tail of [[],[0,0,0],[-.45,-.45,-.45],[[0,.45],[0,.45],[0,.45]]]){
    assert(!go(tail).some(q=>q.event))
  }
})
test('Resume then clear the gate with a real identified charge boundary',()=>{
  const tail=[.45,.45,.45]
  const r=go(tail)
  assert.equal(r.at(-1).event,gate)
  assert.equal(r.at(-1).paid,true)
  assert(!go(tail,Consensus).some(q=>q.event))
  assert(!go(tail,PauseAware,'other').some(q=>q.event))
  assert(!go(tail,PauseAware,null).some(q=>q.event))
  assert.deepEqual(r.slice(0,-1),go(tail.slice(0,2)))
})
test('Substeps retain crossing time and require floor support',()=>{
  const path=[[7.7,0,0],[8.4,0,0],[9,0,0]],x={...origin,point:[7,0,0]}
  const probe=(s,p)=>p.length<=3?null:engine('A')(s,p)
  const grid={nearest:p=>p[0],xyz:x=>[x,0,0],pitch:.15}
  assert.deepEqual(dense(probe,grid)(x,path).hits,[{index:1,point:[8,0,0],bankId:'A'}])
  assert.equal(dense(probe,{...grid,nearest:()=>-1})(x,path),null)
  assert.equal(dense(probe,{...grid,xyz:q=>[q+.2,0,0]})(x,path),null)
  const slip=(s,p)=>{
    const q=probe(s,p)
    if(q)q.points=q.points.map(([x,y,z])=>[x+.02,y,z])
    return q
  }
  assert.equal(dense(slip,grid)(x,path),null)
})
