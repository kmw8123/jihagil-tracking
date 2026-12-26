import assert from 'node:assert/strict'
import test from 'node:test'
import {LiftDetector} from '../lift_link/detector.mjs'
import {DirectionGate} from './efficient.mjs'

const rise=x=>({label:x[25]>0?'ElevatorUp':'ElevatorDown'})
const invert=x=>rise(x.map(v=>-v))
function frame(j,sign){
 const batch={acc:[],gyro:[],pressure:[]}
 for(let i=1;i<=10;i++){
  const t=(10*(j-1)+i)/20
  const z=sign*Math.max(0,Math.min(6,(t-2)*.8))+.05*Math.sin(t*9)
  batch.acc.push([t,.1*Math.sin(t),.25,9.8+Math.cos(2*t)])
  batch.gyro.push([t,.01,0,-.05])
  batch.pressure.push([t,998*Math.exp(-z/8434.5)])
 }
 return batch
}
function compare(sign,modify,predict=rise){
 const model={predict},old=new LiftDetector(model),fast=new DirectionGate(model)
 const directions=new Set()
 for(let j=1;j<=55;j++){
  const x=frame(j,sign)
  modify(j,x)
  const {ms,direction,deltaHeight}=old.update(j*500,x)
  assert.deepEqual(fast.update(j*500,x),{ms,direction,deltaHeight})
  assert.equal(old.previous,fast.previous)
  assert.deepEqual(old.pressure,fast.pressure)
  directions.add(direction)
 }
 assert.ok(fast.scored<fast.calls)
 return {directions,scored:fast.scored}
}
test('efficiency preserves direction and time across both slopes and the full 12s eviction',()=>{
 for(const sign of [-1,1]){
  const run=compare(sign,()=>{})
  assert.deepEqual(run.directions,new Set([0,sign]))
  assert.ok(run.scored>0)
  assert.deepEqual(compare(sign,()=>{},invert).directions,new Set([0]))
 }
})
test('flat, missing and interrupted streams never synthesize an alarm',()=>{
 assert.equal(compare(0,()=>{}).scored,0)
 assert.equal(compare(1,(_,x)=>x.pressure=[]).scored,0)
 assert.equal(compare(1,(_,x)=>x.acc=[]).scored,0)
 compare(-1,(j,x)=>{
  if(j>7&&j<20)x.acc=[]
  if(j>17&&j<=45)x.pressure=[]
  if(j%2)x.gyro=[]
 })
})
test('discarded batches cannot contaminate subsequent causal state',()=>{
 for(const Detector of [LiftDetector,DirectionGate]){
  const d=new Detector({predict:rise})
  d.update(500,frame(1,1))
  const original=JSON.stringify([d.acc,d.gyro,d.pressure,d.time])
  for(const bad of [
   {gyro:[[.3,0,0,0]]},{acc:[[.6,0,NaN,0]]},{pressure:[[1.01,1000]]},
   {acc:[[.7,0,1,0]],pressure:[[.8,998],[.72,999]]},{gyro:[[.7,0,0]]}
  ]){
    assert.throws(()=>d.update(1000,bad),RangeError)
    assert.equal(JSON.stringify([d.acc,d.gyro,d.pressure,d.time]),original)
  }
  assert.throws(()=>d.update(1500,{}),RangeError)
  d.update(1000,frame(2,1))
 }
})
