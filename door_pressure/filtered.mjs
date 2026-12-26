import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {DoorPressure} from './live.mjs'
import {json} from '../station_system/source.mjs'

export class ShortStart extends DoorPressure{
 update(u,p){
  const answer=super.update(u,p)
  if(!answer&&this.base===null&&!p.direction&&this.history.length>=3){
    const tail=this.history.slice(-3).sort((a,b)=>a-b)
    if(tail[2]-tail[0]<=.4)this.base=tail[1]
  }
  return answer
 }
}

const data=JSON.parse(readFileSync(0,'utf8'))
const raw=json(resolve(process.argv[2],'artifacts/line1/dec26/guro-platform/trial-transfer.json'))
const links=raw.inventory.map(c=>({id:'st-1701',from:{point:c.upper,floor:c.fromFloor},
 to:{point:c.lower,floor:c.toFloor},paid:true,approachable:()=>true}))
const klass=process.argv[3]==='short'?ShortStart:DoorPressure
const out=[]
for(const {signals,alarms} of data){
 const table=new Map()
 for(const [i,s] of alarms)table.set(i,table.has(i)&&table.get(i)!==s?null:s)
 let baseline=false
 const signs=new Set()
 for(const c of links){
   const surface={id:c.id,...c.from,paid:true}
   const f=new klass(links)
   for(const [i,pair] of signals.entries()){
    const [sensorMs,hPa]=pair??[null,null]
    const result=f.update(surface,{ms:(i+1)*500,sensorMs,hPa,direction:table.has(i)?table.get(i):0})
    baseline||=f.base!==null
    if(result)signs.add(result.direction)
   }
 }
 out.push({signs:[...signs].sort(),baseline})
}
console.log(JSON.stringify(out))
