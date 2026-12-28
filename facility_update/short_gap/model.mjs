import {Checkpoint} from '../checkpoint/model.mjs'
import {project} from '../contact/model.mjs'
import {advance} from '../residual/model.mjs'
import {proposals} from '../terrain/model.mjs'
import {distance,norm} from '../surface.mjs'

// A short disagreement can preserve a physical hypothesis for further evidence.
// It cannot itself trigger a change of zone, boarding, a new floor or a display.
export function coast(grid,beam,obs,h,prior,wall,events){
  const m=norm(obs.delta)
  if(!(m>.05)||!Number.isFinite(h)||m>1.5)return []
  const states=new Map()
  function save(q){
    const id=[q.w.i,q.w.paid,q.w.transferred,q.key,q.level].join('/')
    if(!states.has(id)||states.get(id).cost>q.cost)states.set(id,q)
  }
  const cloud=proposals(obs.delta,prior)
  for(const p of beam){
    if(p.ride||p.gate||p.events.length!==events||grid.manualRun?.[p.w.i])continue
    let blocked=false
    for(const c of cloud){
      const v=advance(c.x,c.z,p.rx,p.rz,grid.pitch)
      if(v.d>1.500001||!v.d)continue
      const step=project(grid,p.w,v)
      if(!step){blocked=true;continue}
      const {loss,w}=step
      const error=Math.abs(w.point[1]-h)
      const drag=(p.drag??0)*.8+loss
      if(drag>4*grid.pitch||error<=.30||error>1.2||w.paid!==p.w.paid||
        !!w.transferred!==!!p.w.transferred||!grid.level(w.i))continue
      const cost=p.cost+.5*(c.a*c.a+c.k*c.k+(error/.3)**2+(loss/grid.pitch)**2)
      save({...p,w,drag,hold:true,transit:true,rx:v.rx,rz:v.rz,
        cost,length:p.length+distance(p.w.point,w.point)})
    }
    if(wall&&blocked&&Math.abs(h-p.w.point[1])<=.30&&(p.gapM??0)+m<=1){
      save({...p,cost:p.cost+2+.5*(m/.3)**2,hold:true,transit:true,gapM:(p.gapM??0)+m})
    }
  }
  return [...states.values()].sort((a,b)=>a.cost-b.cost).slice(0,6)
}

export class ShortGap extends Checkpoint {
  constructor(input,wall){
    super(input)
    this.wall=wall
    this.gap=0
    this.holds=0
    this.waitForWalk=false
    const verify=this.v
    this.v={get wait(){return verify.wait},step:(r,s)=>{
      if(this.waitForWalk){
        if(r.pending||norm(s.delta)<=.05||!this.t.beam.length||
            distance(this.t.beam[0].w.point,this.lastFoot)<.05){
          if(r.event)return verify.step({...r,pending:true},s)
          return verify.step({...r,event:null,pending:true},s)
        }
        this.waitForWalk=false
      }
      return verify.step(r,s)
    }}
  }
  recover(){
    const priorMultiple=this.stats.multi
    const r=super.recover()
    if(r||this.stats.multi!==priorMultiple||this.v.wait.length||this.gap>=3)return r
    const {before,s}=this.history.at(-1)
    const live=coast(this.env.grid,before.beam,s,this.t.h.at(-1),this.prior,this.wall,this.t.events)
    if(live.length){
      this.t.beam=live
      this.waitForWalk=true
      this.lastFoot=live[0].w.point.slice()
      this.gap++
      this.holds++
    }
    return r
  }
  step(obs){
    const r=super.step(obs)
    if(!r.pending){
      this.gap=0
      if(this.t.beam.some(p=>p.gapM))this.t.beam=this.t.beam.map(p=>({...p,gapM:0}))
    }
    return r
  }
}
export const height=x=>new ShortGap(x,false)
export const both=x=>new ShortGap(x,true)
