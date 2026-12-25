import test from 'node:test'
import assert from 'node:assert/strict'
import {AlignedMapLift} from './aligned.mjs'

const from={floor:'B2',point:[0,0,0]},to={floor:'B1',point:[8,4,0]}
const scene=where=>({...where,id:'A',paid:true})
const link={id:'A',paid:true,from,to,approachable:()=>true,arrival:()=>scene(to)}
const b=[0,0,-2],a=[8,0,-1]
const up={direction:1,height:null},p={direction:1,height:2.4},down={direction:-1,height:null}
const feed={update(ms,batch){return batch.events}}
function trial(policy='guarded',links=[link]){
 const adapter=new AlignedMapLift(links,feed,policy)
 let time=-500
 return (pos,events=[],extra={})=>{
   time+=500
   const fix={source:'external-position',ms:time,position:[...pos],...extra.fix}
   return adapter.advance(extra.surface??scene(from),extra.ms??time,
      extra.noSensor?null:extra.sensorMs??time,pos,{events,independent:extra.noFix?null:fix})
 }
}

test('preserve only origin, never credit previous landing estimates',()=>{
 for(const policy of ['guarded','retain']){
   for(const event of [up,p]){
     for(let early=1;early<=4;early++){
       const step=trial(policy)
       step(b)
       for(let i=0;i<early;i++)assert.equal(step(a),null)
       assert.equal(step(a,[event]),null)
       if(event===up)assert.equal(step(a),null)
       assert.equal(step(a).floor,to.floor)
     }
   }
 }
})

test('arrival older than two seconds cannot restore a source',()=>{
 for(const event of [p,up]){
   const step=trial()
   step(b)
   for(let k=0;k<5;k++)step(a)
   assert.equal(step(a,[event]),null)
   for(let i=0;i<5;i++)assert.equal(step(a),null)
 }
})

test('wrong floor, wrong location, clock, station, fare and lost signals discard the saved origin',()=>{
 const changes=[{noFix:true},{noSensor:true},{fix:{ms:0}},{fix:{source:'route'}},
   {fix:{position:[9,0,-2]}},{fix:{position:[18,0,-1]}},{sensorMs:0},
   {surface:{...scene(from),point:[2,0,0]}},{surface:{...scene(from),paid:false}},
   {surface:{...scene(from),id:'B'}}]
 for(const change of changes){
   const step=trial()
   step(b)
   step(a)
   step(a,[],change)
   step(a,[up])
   for(let i=0;i<4;i++)assert.equal(step(a),null)
 }
})

test('ambiguous landings never become unique just because a signal arrives',()=>{
 const step=trial('guarded',[link,{...link}])
 step(b)
 step(a)
 step(a,[up])
 for(let j=0;j<4;j++)assert.equal(step(a),null)
})

test('stop guard cancels old unconfirmed motion at two seconds',()=>{
 for(const event of [up,p]){
   const step=trial()
   step(b)
   step(b,[event])
   for(let i=0;i<3;i++)step(b)
   for(let j=0;j<5;j++)assert.equal(step(a),null)
 }
})

test('guard leaves a fresh confirmation in progress intact',()=>{
 const step=trial()
 step(b)
 step(b,[up])
 step(b)
 step(b)
 step(a)
 step(a)
 assert.equal(step(a).floor,to.floor)
})

test('reversal or conflicting alarms discard early history',()=>{
 for(const events of [[down],[up,down]]){
   const step=trial()
   step(b)
   step(a)
   step(a,events)
   step(a,[up])
   for(let i=0;i<3;i++)assert.equal(step(a),null)
 }
})

test('out of order callbacks poison this session and a fresh session is required',()=>{
 const step=trial()
 step(b)
 step(a)
 assert.throws(()=>step(a,[up],{ms:0}))
 assert.throws(()=>step(a,[p]))
})

test('an identical, jointly wrong location cannot be disambiguated',()=>{
 const step=trial()
 step(b)
 step(a)
 step(a,[up])
 step(a)
 // Without a truly independent fix both synthetic sources support the same false floor.
 assert.equal(step(a).floor,to.floor)
})
