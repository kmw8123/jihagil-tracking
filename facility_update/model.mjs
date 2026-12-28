// Same online updates on all stations. No target, travel plan, event times,
// truth coordinates or facility labels are arguments to step().
import {distance,advance,vector,norm,turn,dot} from './surface.mjs'
const rotate=([x,z],t,k=1)=>[k*(x*Math.cos(t)-z*Math.sin(t)),k*(z*Math.cos(t)+x*Math.sin(t))]
const angle=(u,v)=>Math.atan2(turn(u,v),dot(u,v))
const square=x=>x*x
function posterior(options){
  // At most one vote per physical gate bank; extra lanes are not extra
  // observations. Keep unverified facilities as competitors, never as fixes.
  const groups=new Map()
  for(const q of options){
    const id=q.link.bankId??q.link.physicalId
    const prev=groups.get(id)
    if(!prev||prev.cost>q.cost)groups.set(id,q)
  }
  const order=[...groups.values()].sort((a,b)=>a.cost-b.cost)
  if(!order.length)return null
  const best=order[0]
  // Null hypothesis: walking past, or a connection absent from this map.
  const wt=q=>Math.exp(-.5*q.cost)
  const weight=wt(best)/(Math.exp(-4.5)+order.reduce((s,q)=>s+wt(q),0))
  return {...best,weight,choices:order.length}
}
export class FacilityFilter{
  constructor(map,origin,prior,probe){
    this.p=origin.point.slice();this.floor=origin.floor;this.paid=origin.paid
    this.origin={point:this.p.slice(),floor:this.floor,paid:this.paid}
    this.prior=prior;this.links=map.links;this.probe=probe
    this.ms=-500;this.height=[];this.moves=[];this.vertical=false
    this.alt=0;this.adjust=0;this.yaw=0;this.factor=1
    this.lastPressure=null;this.broken=false
  }
  pool(gate){
    return this.links.filter(l=>l.from.floor===this.floor&&l.from.paid===this.paid&&
      (l.kind==='gate')===gate)
  }
  observeHeight(pressure){
    if(!(pressure>250&&pressure<1150&&Number.isFinite(pressure))){
      this.broken=true
      this.height=[]
      return false
    }
    this.first??=pressure
    const h=-8434.5*Math.log(pressure/this.first)-this.alt
    this.height.push(h)
    if(this.height.length>5)this.height.shift()
    if(Math.abs(h)>.7)this.vertical=true
    return true
  }
  gate(){
    if(this.vertical||this.moves.length<3)return null
    const net=vector(this.origin.point,this.p),length=norm(net)
    if(length<1)return null
    const recent=this.moves.slice(-4)
    const run=recent.reduce((s,r)=>s+norm(r.v),0)
    const course=recent.reduce(([x,z],r)=>[x+r.v[0],z+r.v[1]],[0,0])
    if(run<1.1||norm(course)<.85*run)return null
    const options=[]
    for(const link of this.pool(true)){
      const axis=link.from.axis
      if(!axis)continue
      const toGate=vector(this.origin.point,link.center)
      const dist=norm(toGate)
      if(dist<.5||dist>length||dot(toGate,axis)<=0)continue
      if(!link.from.axis||dot(course,axis)<.65*run)continue
      const theta=angle(net,toGate)
      const along=rotate(course,theta)
      const exit=length-dist
      if(exit<1.1||exit>4||dot(along,axis)<.90*norm(along))continue
      const cost=square(theta/this.prior.angle_rad)+square(angle(along,axis)/.25)
      if(cost>9)continue
      // Reproject only with already received steps. Check actual entrance,
      // fare crossing count and the floor area beyond the barrier.
      const trail=[];let p=this.origin.point
      for(const m of this.moves)trail.push(p=advance(p,rotate(m.v,theta)))
      const tested=this.probe(this.origin,trail)
      if(!tested||tested.crossings!==1||tested.paid!==link.to.paid)continue
      if(!trail.some(q=>distance(q,link.center)<.85))continue
      options.push({link,cost,theta,factor:1,point:tested.point})
    }
    return posterior(options)
  }
  landing(){
    const history=this.height
    if(this.broken||history.length<5||Math.max(...history)-Math.min(...history)>.35||
       Math.abs(history.at(-1)-history[0])>.12)return null
    const dh=history.at(-1)
    if(Math.abs(dh)<1.5)return null
    const start=this.moves.findIndex(q=>Math.abs(q.h)>.12)
    if(start<0)return null
    const path=this.moves.slice(start)
    const approach=this.moves.slice(0,start)
    const initial=approach.at(-1)?.point??this.origin.point
    const from=vector(this.origin.point,initial),run=vector(initial,this.p)
    const length=norm(run)
    const maxH=Math.max(...path.map(r=>Math.sign(dh)*r.h))
    if(maxH-Math.abs(dh)>.35)return null
    const options=[]
    for(const link of this.pool(false)){
      const a=link.from.point,b=link.to.point,dy=b[1]-a[1],lift=link.kind==='elevator'
      const heightError=dh-dy
      if(Math.sign(dh)!==Math.sign(dy)||Math.abs(heightError)>Math.max(.5,.15*Math.abs(dy)))continue
      const actual=vector(a,b),enter=vector(this.origin.point,a)
      if(lift?length>1.35:(length<1||norm(actual)<1))continue
      // The shaft need not be upright in a schematic model: no PDR vector
      // can provide a cabin's horizontal displacement between landings.
      const theta=lift?(norm(from)>.5?angle(from,enter):0):angle(run,actual)
      const factor=lift||length<2?1:norm(actual)/length
      const inlet=advance(this.origin.point,rotate(from,theta,factor))
      const gap=distance(inlet,a)
      const cost=square(gap/(.75+norm(from)*this.prior.speed_log))+
          square(theta/this.prior.angle_rad)+square(Math.log(factor)/this.prior.speed_log)+
          square(heightError/.45)
      if(cost>9)continue
      if(!lift&&path.some(m=>Math.abs(turn(actual,rotate(m.v,theta)))>.5*norm(actual)))continue
      const steps=[]
      let foot=this.origin.point
      for(const q of approach)steps.push(foot=advance(foot,rotate(q.v,theta,factor)))
      steps.push(a)
      const tested=this.probe(this.origin,steps)
      if(!tested||tested.crossings!==0||tested.paid!==this.paid)continue
      options.push({link,cost,point:b.slice(),theta,factor,dh})
    }
    return posterior(options)
  }
  step({ms,delta,pressure}){
    if(ms!==this.ms+500||!Array.isArray(delta)||delta.length!==2||!delta.every(Number.isFinite)||norm(delta)>1.5)
      throw RangeError('Invalid displacement or clock')
    this.ms=ms
    this.observeHeight(pressure)
    const v=rotate(delta,this.yaw,this.factor)
    this.p=advance(this.p,v)
    if(this.broken&&!this.vertical&&this.first!=null&&this.height.length===5&&
       this.height.every(h=>Math.abs(h)<.12)){
      this.broken=false
      this.origin={point:this.p.slice(),floor:this.floor,paid:this.paid}
      this.moves=[]
    }
    this.moves.push({h:this.height.at(-1),point:this.p,v})
    if(this.moves.length>150){
      const old=this.moves.shift()
      this.origin={point:old.point.slice(),floor:this.floor,paid:this.paid}
    }
    const best=this.vertical?this.landing():this.gate()
    const accepted=best&&best.link.eligible&&best.weight>=.8
    if(accepted){
      const {link,point,theta,factor,dh}=best
      const next={point:point.slice(),floor:link.to.floor,paid:link.to.paid}
      this.adjust=distance(this.p,point)
      this.floor=next.floor;this.paid=next.paid
      this.p=point.slice();this.yaw+=theta;this.factor=Math.max(.5,Math.min(1.5,this.factor*factor))
      if(this.vertical)this.alt+=dh
      this.origin=next;this.moves=[];this.height=[];this.vertical=false
    }
    return {ms,point:this.p.slice(),floor:this.floor,paid:this.paid,pending:this.vertical,
      event:accepted?best.link:null,weight:best?.weight??null,correction:accepted?this.adjust:0}
  }
}
