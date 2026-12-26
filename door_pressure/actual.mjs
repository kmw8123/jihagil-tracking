// Replay each entire record against all ten doors in both directions, independent of label.
import {resolve} from 'node:path'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {DoorPressure} from './live.mjs'
import {json} from '../station_system/source.mjs'
const sample=json(resolve(process.argv[2],'artifacts/line1/dec26/guro-platform/trial-transfer.json'))
assert.equal(sample.failed.length,0)
const links=sample.inventory.map(x=>({id:'st-1701',from:{floor:x.fromFloor,point:x.upper},
 to:{floor:x.toFloor,point:x.lower},paid:true,approachable:()=>true}))
assert.equal(links.length,10)
const material=JSON.parse(readFileSync(0,'utf8'))
const results=[]
for(const {signals,alarms} of material){
 const at=new Map()
 for(const [t,d] of alarms){
   const v=at.get(t)
   at.set(t,v===undefined||v===d?d:null)
 }
 const signs=new Set()
 for(const link of links){
   const surface={id:link.id,...link.from,paid:true}
   const f=new DoorPressure(links)
   for(const [i,pair] of signals.entries()){
      const [sensorMs,hPa]=pair??[null,null]
      const answer=f.update(surface,{ms:(i+1)*500,sensorMs,hPa,direction:at.has(i)?at.get(i):0})
      if(answer)signs.add(answer.direction)
   }
 }
 results.push([...signs].sort())
}
console.log(JSON.stringify(results))
