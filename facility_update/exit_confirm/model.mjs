import {terrain} from '../terrain/model.mjs'
import {distance,vector,dot} from '../surface.mjs'

const len=d=>Math.hypot(d[0],d[1])
const wrap=a=>Math.atan2(Math.sin(a),Math.cos(a))

export class Direction {
  constructor(prior){this.sd=prior.angle_rad;this.last=null}
  update(delta){
    const m=len(delta)
    if(m<1e-8){this.last=null;return delta.slice()}
    const raw=Math.atan2(delta[1],delta[0])
    const turn=this.last==null?0:wrap(raw-this.last)
    const agree=Math.exp(-.5*(turn/(2*this.sd))**2)
    const smooth=raw-.5*turn*agree
    this.last=smooth
    const axis=Math.round(smooth/(Math.PI/4))*Math.PI/4
    const e=wrap(smooth-axis)
    const weight=agree*Math.exp(-.5*(e/this.sd)**2)
    const a=smooth-e*weight
    return [Math.cos(a)*m,Math.sin(a)*m]
  }
}

// Confirm an elevator only after supported motion away from its exit.
// Never change an earlier display or infer a gate crossing on a held step.
export class Verify {
  constructor(origin,prior){
    this.output={...origin};this.wait=[];this.travel=0;this.prior=prior
  }
  step(row,sensor){
    this.travel+=len(sensor.delta)
    if(row.event){
      const link=row.event
      const margin=link.kind==='gate'?Math.max(1.,2.5*this.prior.speed_log*Math.sqrt(2*this.travel)):0
      this.wait.push({link,margin})
    }
    const next=this.wait[0]
    const hold=()=>({...this.output,pending:true,event:null,ms:row.ms})
    if(row.pending)return hold()
    if(next){
      const {link:l,margin}=next
      if(l.to.floor!==row.floor||l.to.paid!==row.paid)return hold()
      if(l.kind==='elevator'){
        if(!(len(sensor.delta)>.05&&distance(row.point,l.to.point)>.30))return hold()
      }else if(l.kind==='gate'){
        if(!l.from.axis||dot(vector(l.center,row.point),l.from.axis)<margin)return hold()
      }
      this.wait.shift()
      this.travel=0
    }
    this.output={point:row.point.slice(),paid:row.paid,floor:row.floor}
    return {...row,event:next?.link??null}
  }
}

export function replay(input,correct=false){
  const {grid,map,prior,probe,origin,observations}=input
  const T=terrain(grid)
  const tracker=new T(map,origin,prior,probe),verifier=new Verify(origin,prior),course=new Direction(prior)
  const raw=[],confirmed=[]
  for(const {delta,ms,pressure} of observations){
    const s={delta:correct?course.update(delta):delta.slice(),ms,pressure}
    const r=tracker.step(s)
    raw.push(r);confirmed.push(verifier.step(r,s))
  }
  return {raw,confirmed}
}
