import {bank,moves} from '../floor_bank/bank.mjs'
import {oneTick} from '../height_hold/model.mjs'

const roundCell=x=>Math.sign(x)*Math.floor(Math.abs(x)+.5+1e-10)
export function advance(x,z,rx,rz,pitch){
  const a=x+rx,b=z+rz
  const dx=roundCell(a/pitch)*pitch,dz=roundCell(b/pitch)*pitch
  return {dx,dz,d:Math.hypot(dx,dz),rx:a-dx,rz:b-dz}
}
export function propose(delta,pitch,prior,all){
  const [x,z]=delta,d=Math.hypot(x,z)
  if(!d||(!all&&d*Math.expm1(3*prior.speed_log)>=pitch/2))
    return moves(delta,pitch,prior)
  const cloud=[]
  for(const i of [0,1,-1,2,-2]){
    const a=i*prior.angle_rad
    for(const j of [0,1,-1,2,-2]){
      const k=prior.speed_log*j
      const c=Math.cos(a)*Math.exp(k),s=Math.sin(a)*Math.exp(k)
      if(d*Math.exp(k)<=1.5+1e-9)cloud.push({x:x*c-z*s,z:x*s+z*c,a,k})
    }
  }
  return [{cloud}]
}

// A different continuous remainder belongs to every retained physical pose.
// No historical event or grid cell is changed to accommodate it.
export function residual(grid,cert,all=true){
  const Policy=bank(grid,cert,(d,p,q)=>propose(d,p,q,all))
  return class Residual extends oneTick(grid,cert,Policy) {
    extend(p,v,h,next){
      if(!v.cloud)return super.extend(p,v,h,q=>{
        if(q.arrival!==p.arrival){q.rx=0;q.rz=0}
        next(q)
      })
      const options=new Map()
      for(const c of v.cloud){
        const step=advance(c.x,c.z,p.rx??0,p.rz??0,grid.pitch)
        if(step.d>1.5+1e-9)continue
        const key=step.dx+','+step.dz
        const D=((c.a-p.a)/this.prior.angle_rad)**2+((c.k-p.k)/this.prior.speed_log)**2
        // Prior shrinks the previous pose bias towards straight motion.
        const cost=D+(c.a/this.prior.angle_rad)**2/5+(c.k/this.prior.speed_log)**2/5
        if(!options.has(key)||options.get(key).cost>cost)
          options.set(key,{...step,a:c.a,k:c.k,cost})
      }
      for(const move of options.values()){
        // A rounded zero from a moving phone cannot be a lift observation.
        if(!move.d&&(p.ride||Math.abs(h-p.w.point[1])>.30))continue
        super.extend({...p,rx:move.rx,rz:move.rz},move,h,q=>{
          if(!move.d)q.cost+=move.cost/2
          next(q)
        })
      }
    }
  }
}
