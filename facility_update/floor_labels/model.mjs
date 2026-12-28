import {Consensus} from '../consensus/model.mjs'
import {distance,signedLevel} from '../surface.mjs'

const height=(p,ref)=>-8434.5*Math.log(p/ref)
const valid=p=>Number.isFinite(p)&&p>250&&p<1150
const stable=v=>v.length===5 && Math.max(...v)-Math.min(...v)<=.35 &&
  Math.abs(v.at(-1)-v[0])<=.12

// Causal shadow walker. Only a static collision surface, registered links,
// verified source material and the same online measurements as Consensus.
export function candidate(grid,cert) {
  return class FloorLabels {
    constructor(map,origin,prior,probe) {
      this.base=new Consensus(map,origin,prior,probe)
      this.margin=Math.exp(2*prior.speed_log)-1
      this.reset(origin)
    }
    reset(pose,arrival=null){
      const i=grid.nearest(pose.point,.34)
      this.live=!!(cert.tread||cert.local.length) && i>=0 &&
        grid.floor(i)===pose.floor && distance(grid.xyz(i),pose.point)<=grid.pitch*.75 &&
        Math.abs(grid.xyz(i)[1]-pose.point[1])<.3
      this.walker={i,point:pose.point.slice(),paid:pose.paid?0:-1,arrived:false}
      this.arrival=arrival
      this.floor=pose.floor
      this.paid=pose.paid
      this.distance=0
      this.active=false
      this.gate=null
      this.flight=null
      this.recent=[]
    }
    fail(base){
      this.live=false
      return this.active?{...base,pending:true,event:null,held:true}:base
    }
    step(sample) {
      const base=this.base.step(sample)
      const {pressure:p,delta}=sample
      if(!valid(p))return this.fail(base)
      if(this.initial===undefined){
        this.initial=p
        this.originY=this.walker.point[1]
      }
      const sensed=this.originY+height(p,this.initial)
      if(base.event?.kind==='elevator' && base.event.eligible &&
          Math.abs(sensed-base.point[1])<=.30) {
        this.reset(base,base.event)
        return base
      }
      if(!this.live)return this.active?{...base,pending:true,event:null,held:true}:base
      const start=this.walker
      let w=start
      const d=Math.hypot(...delta), n=Math.ceil(d/(grid.pitch*.34))
      let fareChanges=0,levelChanges=0
      for(let j=0;j<n;j++){
        const dx=delta[0]/n,dz=delta[1]/n
        const q=grid.walk(w,dx,dz,d/n)
        if(q.transferred || grid.manualRun?.[q.i] ||
          Math.hypot(q.point[0]-w.point[0]-dx,q.point[2]-w.point[2]-dz)>.001)return this.fail(base)
        const dy=q.point[1]-w.point[1]
        if(Math.abs(dy)>.005){
          if(this.gate||!cert.tread || !(cert.tread(q.i)||cert.tread(w.i)))return this.fail(base)
          this.flight??={sign:Math.sign(dy),steps:0,from:w.point[1],first:this.floor}
          if(Math.sign(dy)!==this.flight.sign)return this.fail(base)
          this.flight.steps++
        }
        if((w.paid>=0)!==(q.paid>=0))fareChanges++
        if(grid.floor(w.i)!==grid.floor(q.i))levelChanges++
        w=q
      }
      if(Math.abs(w.point[1]-sensed)>.30 || fareChanges>1 || levelChanges>1)return this.fail(base)
      this.walker=w
      const floor=grid.floor(w.i)
      this.recent.push(sensed)
      if(this.recent.length>5)this.recent.shift()
      let movement=null,event=null
      if(fareChanges){
        if(this.gate||this.flight)return this.fail(base)
        const link=cert.crossing(start,w,this.arrival)
        if(!link || link.from.floor!==this.floor || levelChanges!==Number(!!link.labelOnly))return this.fail(base)
        this.gate={link,lag:Math.max(.65,this.distance*this.margin),at:w.point.slice()}
      }else if(levelChanges&&!this.flight)return this.fail(base)
      this.distance+=d
      if(this.flight){
        const f=this.flight
        if(f.steps>=2 && (sensed-f.from)*f.sign>=1.5 && stable(this.recent) &&
           cert.tread.terminal(w.point[1],f.sign) &&
           (signedLevel(floor)-signedLevel(f.first))*f.sign>0){
          // Verified treads establish movement type but do not identify a
          // specific registered flight, notably on a shared intermediate slab.
          movement=f.sign>0?'stairs-up':'stairs-down'
          this.active=true
          this.floor=floor
          this.flight=null
          this.distance=0
        }
      }
      if(this.gate && distance(w.point,this.gate.at)>this.gate.lag && stable(this.recent)){
        const g=this.gate.link
        if(g.to.floor!==floor || g.to.paid!==(w.paid>=0))return this.fail(base)
        event=g
        this.active=true
        this.floor=floor
        this.paid=g.to.paid
        this.gate=null
        this.distance=0
      }
      if(this.gate||this.flight)return {...base,floor:this.floor,paid:this.paid,pending:true,event:null,held:true}
      if(!this.active)return base
      return {...base,point:w.point.slice(),paid:w.paid>=0,floor:this.floor,
        pending:false,event,weight:null,correction:distance(base.point,w.point),
        spatial:true,material:true,movement}
    }
  }
}
