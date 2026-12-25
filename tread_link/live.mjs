// Version 2 of continuity/live.mjs. Research adapter for the walking surface. No access to StationNavigator,
// an intended gate or a destination. Lift travel is not supported here.
import {TemporalGrid} from '../temporal_input/stream.mjs'
import {gap,levelCode} from '../station_system/tracking.mjs'
const require=ok=>{if(!ok)throw RangeError('Invalid clock, map or motion')}
const cache=new WeakMap()
// Physical rasterisation permits specific adjacent pairs on split treads.
// The link must exist in the live graph and match an exact registered pair.
// The mobile algorithm must never increase its general height tolerance.
export function registered(m,i,j){
 const dh=Math.abs(m.cells[4*i+2]-m.cells[4*j+2])
 if(dh<=285)return true
 if(dh>340||!Array.isArray(m.data.exceptions))return false
 let pairs=cache.get(m)
 if(!pairs){
   pairs=new Set()
   for(const [a,b] of m.data.exceptions){
     require(Number.isInteger(a)&&Number.isInteger(b)&&a>=0&&b>=0&&a<m.data.count&&b<m.data.count)
     require(Math.abs(m.cells[4*a]-m.cells[4*b])+Math.abs(m.cells[4*a+1]-m.cells[4*b+1])===1)
     pairs.add(a+'/'+b);pairs.add(b+'/'+a)
   }
   cache.set(m,pairs)
 }
 return pairs.has(i+'/'+j)
}
const stepX=[1,-1,0,0],stepZ=[0,0,1,-1]
const label=(app,m,i)=>levelCode(app.stationFloorLabel(m.data.station,m.floor(i),m.cells[i*4+2]/1000,m.cells[i*4+1]*m.pitch))

// Explore the directed surface near the current pose. If the measured point
// lies past a corner, a first move away from it can be required. Look-ahead
// is geometric only. Commit at most one tick of the proposed walk.
export function search(app,m,start,xy,level,budget){
 const p=m.pitch,c=m.cells,initial=label(app,m,start)
 const distance=i=>Math.hypot(c[4*i]*p-xy[0],c[4*i+1]*p-xy[1])
 const range=distance(start)
 if(budget<1||range<p*.48||range>7)return []
 const limit=Math.min(Math.floor(5/p),Math.ceil((range+1.25)/p))
 const q=[start],parent=[-1],visited=new Set([start])
 let best=0,cost=range+(initial===level?0:.12),head=0
 for(let depth=1;depth<=limit&&head<q.length;depth++){
   const tail=q.length
   for(;head<tail;head++){
     const i=q[head]
     for(let d=0;d<4;d++){
       const j=m.step(i,stepX[d],stepZ[d])
       if(j<0||visited.has(j)||m.blockers.has(j)||!registered(m,i,j))continue
       if(m.manualRun?.[j]&&!m.manualRun[i])continue
       visited.add(j)
       const f=label(app,m,j)
       if(f!==initial&&f!==level)continue
       const score=distance(j)+.045*p*depth+(f===level?0:.12)
       if(score<cost-1.e-8){cost=score;best=q.length}
       q.push(j);parent.push(head)
     }
   }
   if(cost<.115||depth*p>=range+.65&&cost<.43)break
 }
 const out=[]
 while(best>0){out.push(q[best]);best=parent[best]}
 return out.reverse().slice(0,budget)
}

export class RegisteredWalk{
 constructor(weights,surface,ms,app,map,lift=null){
   require(Number.isSafeInteger(ms)&&ms>=0&&!lift&&surface.id===map.data.station&&map.pitch>0)
   this.started=ms;this.index=0;this.last=-1
   this.surface=surface;this.app=app;this.map=map
   this.model=new TemporalGrid(weights)
   this.cell=map.nearest(surface.point,.24)
   require(this.cell>=0&&gap(map.xyz(this.cell),surface.point)<1e-5&&Math.abs(map.xyz(this.cell)[1]-surface.point[1])<1e-5)
   this.xy=[surface.point[0],surface.point[2]]
 }
 step({station,ms,sensorMs,base,reference,grid,delta}){
   const tick=this.index,s=this.surface,m=this.map
   require(station===s.id&&ms===this.started+500*tick&&Number.isSafeInteger(ms))
   require(sensorMs===null||(Number.isSafeInteger(sensorMs)&&sensorMs>=0&&sensorMs<=ms&&sensorMs>=this.last))
   const fresh=sensorMs!==null&&sensorMs>=this.started&&sensorMs>this.last&&ms-sensorMs<=500
   const ok=fresh&&base?.length===3&&base.every(Number.isFinite)&&Number.isInteger(reference)&&
     reference===base[2]&&delta?.length===2&&delta.every(Number.isFinite)&&Math.hypot(...delta)<=1.50001
   const r=this.model.step(ok?{tick,base,delta,reference,grid}:
    {tick,base:[NaN,NaN,NaN],delta:[NaN,NaN],reference:NaN,grid:tick%2?null:{tick,candidates:[]}})
   const out={station,ms,sensorMs,fieldVerified:false}
   this.index++
   if(sensorMs!==null)this.last=sensorMs
   if(!ok||!r.position.every(Number.isFinite))return {...out,status:'missing'}
   const [x,z,f]=r.position,rate=Math.hypot(...delta),before=s.point
   if(rate>=.04){
     const u=this.xy[0]+delta[0],v=this.xy[1]+delta[1]
     const k=Math.min(.18,.26/Math.max(.01,Math.hypot(x-u,z-v)))
     this.xy=[u+(x-u)*k,v+(z-v)*k]
     const budget=Math.floor((Math.min(1.5,1.8*rate+.08)+1.e-6)/m.pitch)
     const plan=search(this.app,m,this.cell,this.xy,f,budget)
     for(const j of plan){
       const p=m.xyz(j)
       const dx=p[0]-s.point[0],dz=p[2]-s.point[2]
       require(Math.abs(Math.hypot(dx,dz)-m.pitch)<1e-5)
       if(!s.move(dx,dz))break
       require(gap(p,s.point)<1.e-5&&Math.abs(p[1]-s.point[1])<1.e-5)
       this.cell=j
     }
     require(gap(s.point,before)<=1.50001)
   }
   if(!s.accepts(f))return {...out,status:'level_pending'}
   const residual=Math.hypot(x-s.point[0],z-s.point[2])
   const stuck=rate>=.04&&gap(before,s.point)<.001&&residual>.35
   return {...out,status:residual>5?'unresolved':stuck?'blocked':'mapped',
     point:[...s.point],floor:s.floor,paid:s.paid,residual}
 }
}
