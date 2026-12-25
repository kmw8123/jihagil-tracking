import {test} from 'node:test'
import assert from 'node:assert/strict'
import {LiveObservation,MapLift} from './adapter.mjs'

const id='sample'
const from={floor:'B1',point:[0,0,0]},to={floor:'1F',point:[8,4,0]}
const pose=l=>[l.point[0],l.point[2],l===from?-1:1]
const surface=l=>({...l,id,paid:false})
const link={id,from,to,paid:false,approachable:()=>true,arrival:()=>surface(to)}
const source={update(ms,batch){return batch.events}}
const up={direction:1,height:null},other={direction:-1,height:null},pressure={direction:1,height:2}
function rig(links=[link]){
 const session=new MapLift(links,source)
 let ms=-500
 return (events=[],p=from,state='valid')=>{
   ms+=500
   const sensorMs=state==='repeated'?ms-500:ms
   const independent=state==='missing'?null:{
     source:state==='route'?'selected-route':'external-position',
     ms:state==='stale'?ms-500:sensorMs,
     position:state==='distant'?[100,100,1]:state==='floor'?[8,0,2]:pose(p)
   }
   return session.advance(surface(from),ms,state==='lost'?null:sensorMs,pose(p),{events,independent})
 }
}
test('measured pressure keeps the two-fix bridge',()=>{
 const step=rig()
 assert.equal(step(),null)
 assert.equal(step([pressure]),null)
 assert.equal(step([],to,'missing'),null)
 assert.equal(step([],to,'missing').floor,'1F')
})
test('direction only needs three fresh independent fixes',()=>{
 const step=rig()
 step()
 step([up])
 assert.equal(step([],to),null)
 assert.equal(step([],to),null)
 assert.equal(step([],to).floor,'1F')
})
test('the original detector retains actual height, no height is invented',()=>{
 let observed
 const live={press:{pressure:[],update(){return observed}},update(ms,batch){
   this.press.update(ms,batch)
   return batch
 }}
 const model=new LiveObservation(live)
 observed={ms:0,direction:0,deltaHeight:.03}
 assert.deepEqual(model.update(0,[{decisionTime:0,deliveredMs:0,direction:1}]),[up])
 observed={ms:500,direction:-1,deltaHeight:-2.72}
 assert.deepEqual(model.update(500,[{decisionTime:.5,deliveredMs:500,direction:-1}]),
    [{direction:-1,height:-2.72}])
})
test('reject unsupported position evidence and stale times',()=>{
 for(const state of ['route','distant','missing','stale','floor','lost']){
   const step=rig()
   step()
   step([up])
   for(let i=0;i<6;i++)assert.equal(step([],to,state),null)
 }
 const step=rig()
 step()
 step([up])
 step([],to)
 step([],to,'repeated')
 assert.equal(step([],to),null)
})
test('no alternative gate, wrong station, duplicate or blocked approach',()=>{
 for(const choices of [[],[link,link],[{...link,id:'other'}],[{...link,paid:true}],
    [{...link,approachable:()=>false}],[{...link,arrival:()=>surface(from)}],
    [{...link,arrival:()=>({...surface(to),paid:true})}],[{...link,arrival:()=>null}]]){
   const step=rig(choices)
   step()
   step([up])
   for(let i=0;i<6;i++)assert.equal(step([],to),null)
 }
})
test('conflicting alarms, timeouts and invalid readings never open a door',()=>{
 for(const scenario of [[[up,other]],[[up],[other]],[[up],...Array(10).fill([])]]){
   const step=rig()
   step()
   for(const events of scenario)step(events)
   for(let i=0;i<5;i++)assert.equal(step([],to),null)
 }
 for(const height of [0,-1.5,NaN,Infinity,undefined])assert.throws(()=>rig()([{direction:1,height}]))
})
test('arrival requires a prior door fix and an advancing clock',()=>{
 const step=rig()
 step([up])
 for(let i=0;i<6;i++)assert.equal(step([],to),null)
 const session=new MapLift([link],source)
 session.advance(surface(from),0,0,pose(from),{events:[]})
 assert.throws(()=>session.advance(surface(from),1000,1000,pose(from),{events:[up]}))
})
test('repeated motion can hold a valid ride but never create a new destination',()=>{
 const step=rig()
 step()
 for(let i=0;i<20;i++)assert.equal(step([up]),null)
 assert.equal(step([],to),null)
 assert.equal(step([],to),null)
 assert.equal(step([],to).floor,'1F')
})
