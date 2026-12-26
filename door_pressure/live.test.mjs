import assert from 'node:assert/strict'
import {test} from 'node:test'
import {DoorPressure} from './live.mjs'
const unit={id:'study',point:[0,2,0],floor:'1F',paid:true}
const link={id:'study',from:{floor:'1F',point:[0,2,0]},paid:true,
 to:{floor:'3F',point:[0,9,2]},approachable:()=>true}
function replay({links=[link],surface=()=>unit,pair=()=>({}),changes=i=>Math.min(7,Math.max(0,i-6))}={}){
 const session=new DoorPressure(links)
 const results=[]
 for(let i=0;i<26;i++){
  const result=session.update(surface(i),{ms:500*i,sensorMs:500*i,
    direction:i===9?1:0,hPa:1010*Math.exp(-changes(i)/8434.5),...pair(i)})
  if(result)results.push({tick:i,...result})
 }
 return results
}
const once=(index,record)=>i=>i===index?record:{}
test('emits a candidate only after the plateau, no target coordinates',()=>{
 const r=replay()
 assert.equal(r.length,1);assert.equal(r[0].tick,17)
 assert.equal(r[0].floor,'3F');assert.equal(r[0].status,'candidate')
 assert.equal(r[0].fieldVerified,false)
 assert.notEqual(r[0].point,link.to.point)
 assert.deepEqual(r[0].point,link.to.point)
 assert.deepEqual(unit.point,[0,2,0])
})
test('stale, contradictory, missing or discontinuous readings cancel the trip',()=>{
 for(const patch of [{hPa:0},{hPa:null},{hPa:NaN},{sensorMs:3500},{direction:-1},{sensorMs:6200}]){
  assert.deepEqual(replay({pair:once(11,patch)}),[])
 }
 assert.deepEqual(replay({pair:once(9,{direction:0})}),[])
 assert.deepEqual(replay({changes:i=>i<7?0:7}),[])
 assert.deepEqual(replay({changes:i=>Math.min(4,Math.max(0,i-6))}),[])
 assert.deepEqual(replay({changes:i=>i===12?2:Math.min(7,Math.max(0,i-6))}),[])
})
test('wrong paid side, loss of contact or ambiguous landings',()=>{
 for(const patch of [{floor:'B1'},{paid:false},{id:'elsewhere'},{point:[3,2,0]}]){
   assert.deepEqual(replay({surface:i=>i===11?{...unit,...patch}:unit}),[])
 }
 assert.deepEqual(replay({links:[{...link,approachable:()=>false}]}),[])
 assert.deepEqual(replay({links:[link,{...link,to:{floor:'3F',point:[2,9.3,1]}}]}),[])
 assert.deepEqual(replay({links:[{...link,to:{floor:'B2',point:[2,9,1]}}]}),[])
})
test('monotone receiver clock',()=>{
 const session=new DoorPressure([link])
 const event={ms:0,sensorMs:0,hPa:1000}
 session.update(unit,event)
 assert.throws(()=>session.update(unit,event),RangeError)
})
