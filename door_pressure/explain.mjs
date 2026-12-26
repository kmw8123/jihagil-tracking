import {readFileSync} from 'node:fs'
import {DoorPressure} from './live.mjs'
import {resolve} from 'node:path'
import {json} from '../station_system/source.mjs'
const sample=json(resolve(process.argv[2],'artifacts/line1/dec26/guro-platform/trial-transfer.json'))
const links=sample.inventory.map(x=>({id:'st-1701',from:{floor:x.fromFloor,point:x.upper},
 to:{floor:x.toFloor,point:x.lower},paid:true,approachable:()=>true}))
const material=JSON.parse(readFileSync(0,'utf8'))
const rows=[]
for(const {signals,alarms} of material){
 const at=new Map()
 for(const [t,d] of alarms){
   const v=at.get(t)
   at.set(t,v===undefined||v===d?d:null)
 }
 const r={has:signals.some(Boolean),alarm:alarms.length>0,baseline:false,vote:false,rise:false,settled:false,match:false}
 let best=Infinity
 for(const c of links){
   const u={id:c.id,...c.from,paid:true}
   const f=new DoorPressure(links)
   for(const [i,pair] of signals.entries()){
      const [sensorMs,hPa]=pair??[null,null]
      const result=f.update(u,{ms:(i+1)*500,sensorMs,hPa,direction:at.has(i)?at.get(i):0})
      if(result){r.match=true; r.settled=true; r.rise=true; r.vote=true; r.baseline=true; best=0;break}
      if(f.base===null)continue
      r.baseline=true
      if(!f.alarm)continue
      r.vote=true
      const seq=f.history.map(y=>(y-f.base)*f.alarm)
      if(f.progress<3||f.peak<1.5)continue
      r.rise=true
      if(seq.length<5||Math.max(...seq)-Math.min(...seq)>.4)continue
      const mid=seq.sort((a,b)=>a-b)[2]
      if(mid<1.5)continue
      r.settled=true
      const distance=(c.to.point[1]-c.from.point[1])*f.alarm
      if(distance>0)best=Math.min(best,Math.abs(mid-distance))
   }
 }
 r.heightMiss=Number.isFinite(best)&&best>.9
 rows.push(r)
}
console.log(JSON.stringify(rows))
