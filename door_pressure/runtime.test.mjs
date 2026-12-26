import test from 'node:test'
import assert from 'node:assert/strict'
import {packet,ShortStart,LiftHypothesis} from './runtime.mjs'
const surface={id:'S',point:[0,0,0],floor:'1F',paid:false}
const link={id:'S',from:surface,to:{point:[1,7,2],floor:'3F'},paid:false,approachable:()=>true}

test('packet median, sample freshness, vote conflict and missing pressure',()=>{
 assert.deepEqual(packet(1000,[[.5,990],[.501,1000],[.8,1001],[.9,1010],[1.1,900]],[]),
                   {ms:1000,hPa:1001,direction:0,sensorMs:900})
 assert.equal(packet(1000,[[.6,1001],[.8,1000]],[]).hPa,1000.5)
 assert.equal(packet(1000,[],[{direction:-1},{direction:1}]).direction,null)
 assert.equal(packet(1000,[],[]).sensorMs,null)
})
test('a single second of stationary readings enrols a door but does not move user',()=>{
 const f=new ShortStart([link])
 for(let i=0;i<3;i++){
   const res=f.update(surface,{ms:i*500,sensorMs:i*500,hPa:1000,direction:0})
   assert.equal(res,null)
 }
 assert.ok(f.base===0)
 f.update(surface,{ms:1500,sensorMs:null,hPa:null,direction:1})
 assert.equal(f.base,null)
})
test('raw bridge accepts no route or reference and leaves original floor and point unchanged',()=>{
 const model={newSession:()=>({update:ms=>ms===3000?[{direction:1}]:[]})}
 const live=new LiftHypothesis(model,[link])
 assert.throws(()=>live.step(surface,0,{target:'3F'}))
 const out=[]
 for(let i=0;i<20;i++){
  const dh=Math.max(0,Math.min(7,i-3))
  const result=live.step(surface,i*500,{pressure:[[i*.5,1000*Math.exp(-dh/8434.5)]]})
  if(result)out.push(result)
 }
 assert.equal(out.length,1)
 assert.equal(out[0].status,'candidate')
 assert.equal(out[0].fieldVerified,false)
 assert.equal(out[0].floor,'3F')
 assert.equal(surface.floor,'1F')
 assert.deepEqual(surface.point,[0,0,0])
})
