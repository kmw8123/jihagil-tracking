import test from 'node:test'
import assert from 'node:assert/strict'
import {MotionGuard} from './guard.mjs'
import {buildingAxis,rotate} from './bias.mjs'
const axis=buildingAxis([[4,0],[0,4]])
const delta=rotate(.5,0,Math.PI/60)
function fixture(wall=false){
 return new MotionGuard(()=>({
  w:{point:[0,0,0],paid:false},located:true,
  map:{walk(w,x,z){
    return {...w,point:[w.point[0]+x,0,wall?0:w.point[2]+z]}
  }},
  push(ms,x,z){
    if(!Number.isFinite(x)||!Number.isFinite(z))this.located=false
    if(this.located)this.w=this.map.walk(this.w,x,z)
    return [ms]
  }
 }),axis)
}
test('an unobstructed diagonal stays diagonal even with strong corridor evidence',()=>{
 const g=fixture()
 for(let k=1;k<=80;k++){
   assert.deepEqual(g.push(k*500,...delta),[k*500])
   assert.equal(g.trust,false)
   assert.deepEqual(g.w,g.bare.w)
 }
 assert.equal(g.bias.reliable,true)
 assert(g.w.point[2]>2)
})
test('consistent clipping favours a less obstructed hypothesis without copying a cursor',()=>{
 const g=fixture(true)
 let engaged=0
 for(let k=1;k<=80;k++){
   const [x]=g.w.point
   assert.deepEqual(g.push(k*500,...delta),[k*500])
   if(g.trust)engaged++
   assert.notEqual(g.w,g.rotated.w)
   assert.notEqual(g.w,g.bare.w)
   assert(g.w.point[0]-x<=.65)
   assert.equal(g.w.point[2],0)
 }
 assert(engaged>0)
 const p=g.w.point.slice()
 g.push(40500,0,0)
 assert.deepEqual(p,g.w.point)
})
test('missing, late, or implausibly fast increments require a new fix',()=>{
 for(const [time,x,z] of [[1000,null,null],[1300,.5,0],[1000,2,0]]){
   const g=fixture()
   g.push(500,...delta)
   const p=g.w.point.slice()
   g.push(time,x,z)
   g.push(time+500,...delta)
   assert.equal(g.located,false)
   assert.equal(g.trust,false)
   assert.deepEqual(p,g.w.point)
   assert.throws(()=>g.push(time+500,...delta),/Clock/)
 }
})
