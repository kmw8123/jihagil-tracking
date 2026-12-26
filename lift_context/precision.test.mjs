import assert from 'node:assert/strict'
import test from 'node:test'
import {inRange} from './range.mjs'
import {ContextSession} from './precision.mjs'
import {ContextSession as Before} from './candidate.mjs'

function replay(ctor,distance,allow,present){
 const u={id:'S',point:[distance,0,0],floor:'1F',paid:false}
 const link={id:'S',from:{point:[0,0,0],floor:'1F'},to:{point:[0,4,0],floor:'2F'},
    paid:false,approachable:()=>allow}
 const s=new ctor([link]),decisions=[]
 for(let j=0;j<=15;j++){
    const ms=j*500,z=Math.max(0,Math.min(4,(j-4)*.8))
    const result=s.update(u,{ms,sensorMs:present?ms:null,hPa:present?1000*Math.exp(-z/8434.5):null,
       direction:j===7?1:0},present)
    if(result)decisions.push(result)
 }
 assert.deepEqual(u.point,[distance,0,0])
 assert.equal(u.floor,'1F')
 return decisions
}
test('sub-nanometre error is harmless without loosening wall, floor or price-zone gates',()=>{
 assert(!inRange(-1)&&!inRange(Infinity)&&!inRange(NaN))
 for(const pressure of [false,true]){
   const atLimit=replay(Before,1.2,true,pressure)
   assert.equal(atLimit.length,1)
   assert.equal(replay(Before,1.2+6.14e-13,true,pressure).length,0)
   assert.deepEqual(replay(ContextSession,1.2+6.14e-13,true,pressure),atLimit)
   assert.equal(replay(ContextSession,1.2+2.19e-7,true,pressure).length,0)
   assert.equal(replay(ContextSession,1.5,true,pressure).length,0)
   assert.equal(replay(ContextSession,.02,false,pressure).length,0)
 }
})
