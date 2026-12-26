import {readFileSync} from 'node:fs'
import {createInterface} from 'node:readline'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {loadLift} from '../lift_causal/portable.mjs'
import {packet} from '../door_pressure/runtime.mjs'
import {efficient} from '../door_pressure/efficient.mjs'
import {ContextSession} from './candidate.mjs'
const model=await loadLift(readFileSync(process.argv[2]),readFileSync(process.argv[3]))
const runtime=efficient(model)
const doors=JSON.parse(readFileSync(resolve(process.argv[4],'artifacts/line1/dec26/guro-platform/trial-transfer.json'),'utf8')).inventory
const links=doors.map(c=>({id:'st-1701',from:{point:c.upper,floor:c.fromFloor},
 to:{point:c.lower,floor:c.toFloor},paid:true,approachable:()=>true}))
assert.equal(links.length,10)
function unpack(encoded,n){
 const b=Buffer.from(encoded,'base64'),out=[]
 assert.equal(b.length%(8*n),0)
 for(let i=0;i<b.length;i+=8*n)out.push(Array.from({length:n},(_,j)=>b.readDoubleLE(i+j*8)))
 return out
}
function trial({a,g,p}){
 const src={acc:unpack(a,4),gyro:unpack(g,4),pressure:unpack(p,2)}
 const first=Math.min(...Object.values(src).map(v=>v[0]?.[0]??Infinity))
 const last=Math.max(...Object.values(src).map(v=>v.at(-1)?.[0]??0))
 const detector=runtime.newSession()
 const states=links.map(()=>new ContextSession(links))
 const pos={acc:0,gyro:0,pressure:0}
 const signs=new Set(),alarms=new Set(),barometric=new Set(),inertial=new Set()
 let frames=0,baseline=false
 for(let j=Math.ceil(2*first);j<=Math.ceil(2*last);j++){
   const ms=j*500,batch={}
   for(const [k,v] of Object.entries(src)){
     const start=pos[k]
     while(pos[k]<v.length&&v[pos[k]][0]<=j*.5)pos[k]++
     batch[k]=v.slice(start,pos[k])
   }
   const issued=detector.update(ms,batch)
   for(const e of issued)alarms.add(e.direction)
   const event=packet(ms,batch.pressure,issued)
   for(let i=0;i<links.length;i++){
    const out=states[i].update({id:'st-1701',...links[i].from,paid:true},event,batch.pressure.length>0)
    if(out){
     signs.add(out.direction)
     const collector=out.evidence==='pressure'?barometric:inertial
     collector.add(out.direction)
    }
    baseline||=states[i].pressure.base!==null
   }
   frames++
 }
 return {barometric:[...barometric].sort(),inertial:[...inertial].sort(),signs:[...signs].sort(),alarms:[...alarms].sort(),baseline,frames,scored:detector.press.scored}
}
for await(const line of createInterface({input:process.stdin})){
 const result=trial(JSON.parse(line))
 console.log(JSON.stringify(result))
}
