// A second, strictly causal spatial update. Never alter an earlier decision.
import {Cabin} from '../cabin.mjs'
import {advance,distance,vector,dot,turn,norm} from '../surface.mjs'
import {validateExit} from './landing.mjs'

const sum=vs=>vs.reduce(([a,b],[x,y])=>[a+x,b+y],[0,0])
const bank=l=>l.bankId??l.physicalId
const rotate=([x,y],angle,factor)=>{
  const c=factor*Math.cos(angle),s=factor*Math.sin(angle)
  return [x*c-y*s,x*s+y*c]
}
const sq=x=>x*x
const angle=(a,b)=>Math.atan2(turn(a,b),dot(a,b))
const valid=p=>p>250&&p<1150&&Number.isFinite(p)
const height=(p,ref)=>-8434.5*Math.log(p/ref)

// Detect an interval of sustained pressure change, not the first absolute
// departure from the starting value. The plateau must be observed in full.
export function interval(rows){
  const n=rows.length
  if(n<10||!rows.slice(-5).every(q=>valid(q.pressure)))return null
  const finish=n-5, ref=rows[finish].pressure
  const levels=rows.map(q=>valid(q.pressure)?height(q.pressure,ref):NaN)
  const stable=levels.slice(finish)
  if(Math.max(...stable)-Math.min(...stable)>.35||Math.abs(stable.at(-1))>.12)return null
  let prev=finish,start=finish,sign=0,quiet=0
  for(let j=finish-1;j>=0;j--){
    if(!Number.isFinite(levels[j]))continue
    const gap=prev-j
    if(gap>5)break
    const speed=(levels[prev]-levels[j])/gap
    if(Math.abs(speed)>1.25)return null
    if(Math.abs(speed)<.06){
      if(!sign||++quiet>=2)break
    }else{
      if(sign&&speed*sign<0)break
      if(!sign)sign=Math.sign(speed)
      start=j;quiet=0
    }
    prev=j
  }
  if(!sign||finish-start<4||Math.abs(levels[start])<1.5)return null
  const dh=-levels[start]
  const prior=levels.slice(0,start+1).filter(Number.isFinite)
  if(prior.length<2||prior.some(h=>(h+dh)*sign>1.2))return null
  const approach=rows.slice(0,start+1).map(q=>q.delta)
  const during=rows.slice(start+1,finish+1).map(q=>q.delta)
  const tail=rows.slice(finish+1).map(q=>q.delta)
  return {approach,during,tail,dh}
}
function score(origin,link,obs,prior){
  const {approach,during,tail,dh}=obs
  const a=link.from,b=link.to
  if(link.kind==='gate'||a.floor!==origin.floor||!b.floor||a.floor===b.floor)return null
  const rise=b.point[1]-a.point[1]
  if(Math.sign(rise)!==Math.sign(dh)||Math.abs(dh-rise)>Math.max(.55,.16*Math.abs(rise)))return null
  const route=sum(approach),entry=vector(origin.point,a.point)
  const run=sum(during),leg=vector(a.point,b.point)
  const moved=norm(route),chord=norm(entry),ride=norm(run)
  const stopped=ride<=1.35&&during.reduce((s,v)=>s+norm(v),0)<=2
  const elevator=link.kind==='elevator'
  if(elevator&&!stopped)return null
  if(stopped&&link.kind==='stairs')return null
  let theta=0,factor=1
  if(moved>=1&&chord>=1){
    theta=angle(route,entry)
    factor=chord/moved
  }else if(distance(advance(origin.point,route),a.point)>.65)return null
  else if(!stopped&&ride>1&&norm(leg)>1){
    theta=angle(run,leg)
    factor=norm(leg)/ride
  }
  const cost0=sq(theta/prior.angle_rad)+sq(Math.log(factor)/prior.speed_log)+sq((dh-rise)/.5)
  if(!Number.isFinite(cost0)||cost0>12)return null
  let cost=cost0
  if(!stopped){
    if(ride<1||norm(leg)<1)return null
    const corrected=rotate(run,theta,factor)
    if(dot(corrected,leg)<=0)return null
    cost+=sq(angle(corrected,leg)/prior.angle_rad)+sq(Math.log(norm(corrected)/norm(leg))/(2*prior.speed_log))
    if(cost>12)return null
  }
  let foot=origin.point
  const path=approach.map(v=>foot=advance(foot,rotate(v,theta,factor)))
  if(distance(a.point,foot)>.65)return null
  if(distance(a.point,foot)>.001)path.push(a.point.slice())
  return {link,cost,path,tail:tail.map(v=>rotate(v,theta,factor)),theta,factor,stopped}
}
function legal(probe,origin,trail,gates,map){
  const q=probe(origin,trail.path)
  if(!q||q.paid!==trail.link.from.paid||distance(q.point,trail.link.from.point)>.08||
     Math.abs(q.point[1]-trail.link.from.point[1])>.32)return false
  if(!q.crossings)return !gates.length&&origin.paid===q.paid
  if(q.crossings!==1||q.hits?.length!==1||gates.length>1)return false
  const hit=q.hits[0]
  if(!hit?.bankId||!Number.isInteger(hit.index)||hit.index<0||hit.index>=trail.path.length)return false
  if(gates.length&&bank(gates[0])!==hit.bankId)return false
  return map.links.some(l=>l.kind==='gate'&&l.eligible&&bank(l)===hit.bankId&&
    l.from.floor===origin.floor&&l.to.floor===origin.floor&&l.from.paid===origin.paid&&l.to.paid===q.paid)
}

// Return one real landing, never a virtual average between platforms.
// Two distinct passages may support that position without identifying a device.
export function resolve(map,origin,prior,probe,rows,gates){
  const obs=interval(rows)
  if(!obs)return null
  const options=[],unsupported=[]
  for(const link of map.links){
    const trial=score(origin,link,obs,prior)
    if(!trial)continue
    if(!link.eligible){unsupported.push(trial);continue}
    if(!legal(probe,origin,trial,gates,map))continue
    const exit=validateExit(probe,link,trial.tail)
    if(!exit)continue
    options.push({...trial,...exit})
  }
  if(!options.length)return null
  const groups=new Map()
  for(const q of options){
    const k=JSON.stringify([q.link.kind,bank(q.link),q.link.to.floor,q.link.to.paid])
    if(!groups.has(k)||groups.get(k).cost>q.cost)groups.set(k,q)
  }
  const ranked=[...groups.values()].sort((a,b)=>a.cost-b.cost)
  const best=ranked[0]
  if(best.cost>9||unsupported.some(q=>q.cost<=best.cost+2))return null
  // Nearby unmapped entrances cannot be ruled out by the collision check.
  const plausible=ranked.filter(q=>q.cost<=best.cost+4.6)
  if(plausible.some(q=>q.floor!==best.floor||q.paid!==best.paid||distance(q.point,best.point)>2.5))return null
  const support=Math.exp(-best.cost*.5)
  const share=support/(Math.exp(-6)+ranked.reduce((w,q)=>w+Math.exp(-q.cost*.5),0))
  // Standing on an escalator is insufficient to recognize the equipment.
  const ambiguous=best.stopped&&map.links.some(l=>l.kind!=='gate'&&l.kind!==best.link.kind&&
      l.from.floor===origin.floor&&distance(best.link.from.point,l.from.point)<=2.5&&
      Math.sign(l.to.point[1]-l.from.point[1])===Math.sign(obs.dh))
  const identified=plausible.length===1&&share>=.8&&!ambiguous&&
      !(best.stopped&&best.link.kind==='escalator')
  return {point:best.point,paid:best.paid,floor:best.floor,event:identified?best.link:null,
    share,choices:plausible.length,theta:best.theta,factor:best.factor}
}

export class Consensus extends Cabin{
  constructor(map,origin,prior,probe){
    super(map,origin,prior,probe)
    this.inventory=map
    this.rebase()
  }
  rebase(){
    this.ref={floor:this.floor,paid:this.paid,point:this.p.slice()}
    this.buffer=[];this.gates=[];this.expired=false
  }
  step(sample){
    const r=super.step(sample)
    if((r.event&&r.event.kind!=='gate')||r.rejoin||r.levelReturn||r.pulse){
      this.rebase()
      return r
    }
    if(r.event){
      this.gates.push(r.event)
      if(this.expired||this.gates.length>1){
        this.rebase()
        return r
      }
    }
    if(this.expired)return r
    this.buffer.push({pressure:sample.pressure,delta:sample.delta.slice()})
    if(this.buffer.length>150){
      this.expired=true;this.buffer=[];return r
    }
    if(!r.pending||r.event||!valid(sample.pressure))return r
    const q=resolve(this.inventory,this.ref,this.prior,this.probe,this.buffer,this.gates)
    if(!q)return r
    this.p=q.point.slice();this.floor=q.floor;this.paid=q.paid
    if(q.event){this.yaw=q.theta;this.factor=q.factor}
    this.alt=height(sample.pressure,this.first)
    this.vertical=false;this.moves=[];this.height=[];this.broken=false
    this.longGap=false;this.waiting=null;this.gap=0;this.lastValid=0
    this.origin={floor:this.floor,paid:this.paid,point:this.p.slice()}
    this.rebase()
    return {...r,point:this.p.slice(),floor:this.floor,paid:this.paid,pending:false,
      event:q.event,weight:q.share,correction:distance(r.point,this.p),spatial:true,choices:q.choices}
  }
}
