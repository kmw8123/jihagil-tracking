import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {ContextSession} from './candidate.mjs'
const observations=JSON.parse(readFileSync(0,'utf8'))
const data=JSON.parse(readFileSync(resolve(process.argv[2],
 'artifacts/line1/dec26/guro-platform/trial-transfer.json'),'utf8'))
assert.equal(data.ok.length,56)
assert.equal(data.failed.length,0)
const links=data.inventory.map(c=>({id:'st-1701',from:{point:c.upper,floor:c.fromFloor},
 to:{point:c.lower,floor:c.toFloor},paid:true,approachable:()=>true}))
assert.equal(links.length,10)
const all=[]
for(const {signals,alarms} of observations){
 const table=new Map()
 for(const [i,s] of alarms)table.set(i,table.has(i)&&table.get(i)!==s?null:s)
 const pressure=new Set(),inertial=new Set(),allSigns=new Set()
 let withdrew=false
 for(const c of links){
   const u={id:c.id,...c.from,paid:true}
   const run=new ContextSession(links)
   for(const [i,pair] of signals.entries()){
    const [sensorMs,hPa]=pair??[null,null]
    const pending=run.imu.hold!==null
    const answer=run.update(u,{ms:(i+1)*500,sensorMs,hPa,direction:table.has(i)?table.get(i):0},pair!==null)
    if(pending&&pair!==null)withdrew=true
    if(answer){
     assert.equal(answer.status,'hypothesis')
     assert.equal(answer.fieldVerified,false)
     const target=answer.evidence==='pressure'?pressure:inertial
     target.add(answer.direction)
     allSigns.add(answer.direction)
    }
   }
 }
 all.push({pressure:[...pressure].sort(),inertial:[...inertial].sort(),combined:[...allSigns].sort(),withdrew})
}
console.log(JSON.stringify(all))
