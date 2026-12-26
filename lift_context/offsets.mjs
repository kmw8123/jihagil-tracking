import {compatible} from './range.mjs'
import {gap} from '../station_system/tracking.mjs'
import {startingDoors,resolveLanding} from './candidate.mjs'

export function checkDrift(links,report,rounded=false,misses=null){
 const options=rounded?(links,u)=>links.filter(c=>compatible(u,c)):startingDoors
 for(const link of links){
  const d=Math.sign(link.to.point[1]-link.from.point[1])
  const at=link.begin()
  const fixed=resolveLanding(startingDoors(links,at),d)
  for(const radius of [.5,1,1.2,1.5]){
   const b=report[radius]??={attempts:0,partial:0,changed:0,exact:0,wrongFloor:0,wrongDoor:0,unknown:0,wasAmbiguous:0,...(rounded?{restored:0,maxExcessMetres:0,lost:0}: {})}
   for(let i=0;i<8;i++){
    b.attempts++
    const m=link.begin(),start=[...m.point],dx=radius*Math.cos(i*Math.PI/4),dz=radius*Math.sin(i*Math.PI/4)
    const expected=[start[0]+dx,start[1],start[2]+dz]
    let changed=false
    for(let k=0;k<15;k++){
     m.move(dx/15,dz/15)
     if(m.floor!==at.floor||m.paid!==at.paid||Math.abs(m.point[1]-start[1])>.06501){changed=true;break}
    }
    if(changed){b.changed++;continue}
    if(gap(expected,m.point)>.05){b.partial++;continue}
    const result=resolveLanding(options(links,m),d)
    if(rounded){
     const original=resolveLanding(startingDoors(links,m),d)
     if(!original&&result){
       b.restored++
       b.maxExcessMetres=Math.max(b.maxExcessMetres,gap(m.point,link.from.point)-1.2)
     }
     if(original&&!result)b.lost++
    }
    if(misses&&radius===1.2&&fixed&&!result){
      const byId=misses[link.id]??={blocked:0,far:0,many:0,min:100,max:0}
      const distance=gap(m.point,link.from.point)
      byId.max=Math.max(byId.max,distance)
      byId.min=Math.min(byId.min,distance)
      byId[distance>1.2+1e-9?'far':!link.approachable(m)?'blocked':'many']++
    }
    if(!fixed)b.wasAmbiguous++
    if(!result)b.unknown++
    else if(result.floor!==link.to.floor)b.wrongFloor++
    else if(!result.point||gap(result.point,link.to.point)>.25)b.wrongDoor++
    else b.exact++
   }
  }
 }
 return report
}
