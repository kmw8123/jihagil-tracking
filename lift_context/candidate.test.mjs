import test from 'node:test'
import assert from 'node:assert/strict'
import {InertialContext,resolveLanding,ContextSession} from './candidate.mjs'
const u={id:'S',point:[0,0,0],floor:'1F',paid:true}
const to=(floor,y,x=0)=>({id:'S',from:u,to:{floor,point:[x,y,0]},paid:true,approachable:()=>true})
const up=to('2F',5),further=to('3F',10),down=to('B1',-5)
function armed(links=[up,down],unit=u){
 const s=new InertialContext(links)
 assert.equal(s.update(unit,0,0,false),null)
 assert.equal(s.update(unit,500,0,false),null)
 return s
}
test('same direction can have zero, one or several reachable floors',()=>{
 assert.equal(resolveLanding([up,further],1),null)
 assert.equal(resolveLanding([up],-1),null)
 assert.equal(resolveLanding([up,down],1).floor,'2F')
 assert.equal(resolveLanding([up,down],-1).floor,'B1')
 const choice=resolveLanding([up,to('2F',5,3)],1)
 assert.equal(choice.floor,'2F')
 assert.equal(choice.point,null)
})
test('conflict, new pressure and changing fare invalidate the pending hypothesis',()=>{
 const original=structuredClone(u)
 for(const [unit,sign,received] of [[u,-1,false],[u,1,true],[{...u,paid:false},0,false]]){
  const s=armed()
  const out=s.update(u,1000,1,false)
  assert.equal(out.status,'hypothesis')
  assert.equal(out.fieldVerified,false)
  assert.equal(s.update(u,1500,1,false),null)
  assert.ok(s.hold)
  assert.equal(s.update(unit,2000,sign,received),null)
  assert.equal(s.hold,null)
 }
 assert.deepEqual(u,original)
})
test('no inference beyond the door, across walls or through unsteady contact',()=>{
 for(const unit of [{...u,id:'T'},{...u,point:[1.21,0,0]},{...u,point:[0,0]},{...u,floor:'2F'}]){
  assert.equal(armed(undefined,unit).update(unit,1000,1,false),null)
 }
 const s=armed([{...up,approachable:()=>false}])
 assert.equal(s.update(u,1000,1,false),null)
 assert.equal(armed().update(u,1500,1,false),null)
 assert.equal(armed([up,further]).update(u,1000,1,false),null)
 assert.equal(armed([up,{...further,approachable:()=>false}]).update(u,1000,1,false).floor,'2F')
 assert.throws(()=>armed().update(u,500,1,false),RangeError)
})
test('a prior pressure sample cannot be forgotten after a long outage',()=>{
 const session=new ContextSession([up])
 for(let i=0;i<80;i++){
  const result=session.update(u,{ms:500*i,sensorMs:i===0?0:null,hPa:i===0?1000:null,direction:i>4?1:0},i===0)
  assert.equal(result,null)
 }
 assert.equal(session.imu.seen,true)
})
test('late arrival of pressure clears inertial candidate even without a fresh aggregate',()=>{
 const s=armed()
 assert.ok(s.update(u,1000,-1,false))
 assert.equal(s.update(u,1500,0,true),null)
 assert.equal(s.hold,null)
 assert.equal(s.update(u,2000,-1,false),null)
})
test('a second newly reachable stop prevents a premature decision',()=>{
 let reachable=false
 const s=armed([up,{...further,approachable:()=>reachable}])
 reachable=true
 for(let j=2;j<9;j++)assert.equal(s.update(u,500*j,1,false),null)
})
