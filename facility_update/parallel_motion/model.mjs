import {Filter} from '../corridor_graph/model.mjs'
import {distance,dot} from '../surface.mjs'

export const quiet=ms=>({ms,pending:true,event:null})
const key=e=>e.directionId
const same=(a,b)=>a.floor===b.floor&&a.paid===b.paid
const close=(a,b)=>same(a,b)&&distance(a.point,b.point)<=2.5
const prefix=(a,b)=>a.length<=b.length&&a.every((id,i)=>b[i]===id)

export function traversable(f,b,probe){
  if(!same(f,b)||b.event)return false
  if(b.flight||f.flight){
    return !!b.flight&&b.flight.direction===f.flight?.direction&&
      b.flight.progress>=f.flight.progress
  }
  if(!probe)return false
  const t=probe({floor:f.floor,paid:f.paid,point:f.point},[b.point])
  return !!t&&!t.crossings&&t.paid===f.paid&&distance(t.point,b.point)<.001&&Math.abs(t.point[1]-b.point[1])<.01
}
export class Coupled {
  constructor(input,guard=false){
    this.filters=[new Filter(input,40,2),new Filter(input,40,6)]
    this.probe=input.probe
    this.guard=guard
    this.hist=[[],[]]
    this.published=[]
    this.last={...input.origin,ms:-500}
    this.agree=-500
    this.switched=false
    this.hold=null
    this.stats={switched:0,blocked:0,wait:0,confirmed:0,unconfirmed:0}
  }
  get beam(){return this.filters[+this.switched].beam}
  step(obs){
    const out=this.filters.map(t=>t.step(obs))
    return this.choose(obs,out,this.filters.map(t=>!!t.beam.length))
  }
  choose({ms,delta},out,alive){
    for(let i=0;i<2;i++){
      const r=out[i]
      if(!r.pending&&r.event)this.hist[i].push(key(r.event))
    }
    const [a,b]=out
    const [x,y]=this.hist
    if(!this.switched&&!a.pending&&!b.pending&&close(a,b)&&x.length===y.length&&prefix(x,y))this.agree=ms
    if(!this.switched&&!alive[0]&&alive[1]){
      if(b.pending)return quiet(ms)
      const f=this.last
      const possible=ms-this.agree<=8000&&prefix(this.published,y)&&
        y.length===this.published.length&&
        distance(f.point,b.point)<=Math.min(5,(ms-f.ms)*.003)&&traversable(f,b,this.probe)
      if(!possible){++this.stats.blocked;return quiet(ms)}
      this.switched=true
      this.hold=null
      ++this.stats.switched
    }
    const i=+this.switched
    const r=out[i]
    if(this.guard){
      if(!this.hold&&r.event?.kind==='gate'&&alive[1-i]&&
          this.hist[1-i][this.published.length]!==key(r.event)){
        this.hold={event:r.event,total:0}
        ++this.stats.wait
        return quiet(ms)
      }
      if(this.hold){
        const g=this.hold.event
        this.hold.total+=dot(delta,g.from.axis)
        if(r.pending||r.paid!==g.to.paid||r.floor!==g.to.floor||r.event||
           (this.hist[1-i][this.published.length]!==key(g)&&this.hold.total<1.0)){
          ++this.stats.unconfirmed
          return quiet(ms)
        }
        this.hold=null
        ++this.stats.confirmed
        return this.emit({...r,event:g})
      }
    }
    return this.emit(r)
  }
  emit(r){
    if(!r.pending){
      this.last=r
      if(r.event)this.published.push(key(r.event))
    }
    return r
  }
}

export const relay=input=>new Coupled(input)
export const guarded=input=>new Coupled(input,true)
