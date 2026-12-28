import {distance,vector,dot,norm} from '../surface.mjs'
import {Retrace} from '../retrace/model.mjs'
import {contact} from '../contact/model.mjs'

const good=p=>Number.isFinite(p)&&p>250&&p<1150
const paid=p=>p.w.paid>=0
const approx=(a,b)=>Math.abs(a-b)<=.30
const up=l=>Math.sign(l.to.point[1]-l.from.point[1])

function door(grid,probe,p,l,incoming,prior){
  const a=p.w.point,b=l.from.point
  const d=distance(a,b)
  const r=Math.min(4,Math.max(1.5,2*prior.speed_log*Math.sqrt(2*p.length)))
  if(d>r||!approx(a[1],b[1])||p.gate||p.transit||p.ride||p.hold)return false
  if(p.level!==l.from.floor||paid(p)!==l.from.paid||paid(p)!==l.to.paid)return false
  if(d>.75&&dot(vector(a,b),incoming)<-.5*d*norm(incoming))return false
  const m=probe({floor:p.level,paid:paid(p),point:a},[b])
  if(!m||m.crossings||m.paid!==paid(p)||distance(m.point,b)>.03||!approx(m.point[1],b[1]))return false
  const steps=Math.ceil(d/grid.pitch)
  let w=p.w
  for(let i=steps;i>0;i--){
    const [x,z]=vector(w.point,b).map(v=>v/i)
    const q=grid.walk(w,x,z,Math.hypot(x,z))
    if(q.paid!==w.paid||!!q.transferred!==!!w.transferred||grid.manualRun?.[q.i]||
       grid.level(q.i)!==p.level||!approx(q.point[1],a[1])||
       Math.hypot(q.point[0]-w.point[0]-x,q.point[2]-w.point[2]-z)>.001)return false
    w=q
  }
  return distance(w.point,b)<.03
}
export function landing({beam,base,incoming,heights,events},{grid,probe,map,prior}){
  if(heights.length<5||!beam.length||!Number.isFinite(base)||!heights.every(Number.isFinite))return
  const tail=heights.slice(-4)
  if(Math.max(...tail)-Math.min(...tail)>.45)return
  const h=tail.reduce((a,b)=>a+b,0)/tail.length
  const sign=Math.sign(h-base)
  if(Math.abs(h-base)<1.5||norm(incoming)<.10)return
  let high=0
  for(const y of heights){
    const dy=sign*(y-base)
    if(dy<high-.45)return
    high=Math.max(high,dy)
  }
  const candidates=[]
  const mass=beam.reduce((s,p)=>s+Math.exp(-p.cost),0)
  for(const l of map.links){
    if(l.kind!=='elevator'||up(l)!==sign||!approx(l.from.point[1],base)||!approx(l.to.point[1],h)||
       l.from.floor===l.to.floor)continue
    const support=beam.filter(p=>p.events.length===events&&door(grid,probe,p,l,incoming,prior))
    if(!support.length)continue
    if(!l.eligible||!l.directionKnown||!l.directionId)return
    if(map.links.some(f=>['stairs','escalator'].includes(f.kind)&&f.from.floor===l.from.floor&&
      distance(f.from.point,l.from.point)<2.5&&up(f)===sign))return
    const i=grid.nearest(l.to.point,.34)
    if(i<0||grid.level(i)!==l.to.floor||grid.manualRun?.[i]||
       !approx(grid.xyz(i)[1],l.to.point[1])||distance(grid.xyz(i),l.to.point)>grid.pitch*.75)return
    candidates.push({l,i,support})
  }
  if(candidates.length!==1)return
  const {l,i,support}=candidates[0]
  const p=support[0]
  const votes=support.filter(q=>q.key===p.key&&q.w.paid===p.w.paid&&!!q.w.transferred===!!p.w.transferred)
  if(votes.reduce((s,q)=>s+Math.exp(-q.cost),0)<.8*mass)return
  const w={...p.w,i,point:grid.xyz(i)}
  return {w,level:l.to.floor,y:w.point[1],rx:0,rz:0,a:0,k:0,cost:0,length:0,
    events:[...p.events,l],key:p.key+'|'+l.directionId}
}
export class LiftAnchor extends Retrace{
  constructor(input){
    super(input,contact)
    this.env=input;this.recent=[];this.pause=null;this.rescues=0
  }
  step(s){
    const t=this.t
    const still=norm(s.delta)<1e-8
    if(!good(s.pressure)||!good(t.ref)||this.v.wait.length)this.pause=null
    if(still&&good(s.pressure)&&good(t.ref)){
      if(this.recent.length&&t.beam.length&&!this.v.wait.length){
        const incoming=this.recent.reduce(([x,z],[a,b])=>[x+a,z+b],[0,0])
        this.pause={incoming,heights:[],beam:t.beam.slice(),base:t.h.at(-1),events:t.events}
      }
      this.recent=[]
      if(this.pause){
        this.pause.heights.push(t.origin-8434.5*Math.log(s.pressure/t.ref))
        if(this.pause.heights.length>120)this.pause=null
      }
    }else{
      if(!t.beam.length&&this.pause&&this.pause.events===t.events&&norm(s.delta)>.05&&good(s.pressure)){
        const p=landing(this.pause,this.env)
        if(p){
          t.beam=[p];t.h=this.pause.heights.slice(-4);t.moved=true
          this.rescues++
        }
      }
      this.pause=null
      this.recent.push(s.delta.slice())
      if(this.recent.length>4)this.recent.shift()
    }
    const row=super.step(s)
    if(row.event||this.v.wait.length)this.pause=null
    return row
  }
}
export const tracker=x=>new LiftAnchor(x)
