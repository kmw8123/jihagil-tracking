import {Consensus} from '../consensus/model.mjs'
import {distance,signedLevel} from '../surface.mjs'
import {validateExit} from '../consensus/landing.mjs'

const sq=x=>x*x
const valid=p=>p>250&&p<1150&&Number.isFinite(p)
const stable=h=>h.length===5 && Math.max(...h)-Math.min(...h)<=.35 &&
  Math.abs(h.at(-1)-h[0])<=.12
const stamp=(p,s)=>({...p,events:[...p.events,s],key:p.key+'|'+s.id})
const group=p=>p.key+'/'+p.floor+'/'+p.paid
const hold=p=>!!(p.ride||p.flight||p.gate)
const width=40

// Approximate a continuous angular / log-stride prior with reachable
// neighbouring cells. No global translation to the nearest facility.
export function moves(delta,pitch,prior) {
  const [x,z]=delta,d=Math.hypot(x,z)
  if(d===0)return [{dx:0,dz:0,d:0,a:0,k:0}]
  const at=Math.atan2(z,x), max=Math.min(1.5,d*Math.exp(3*prior.speed_log))
  const radius=Math.ceil(max/pitch), options=[]
  for(let i=-radius;i<=radius;i++)for(let j=-radius;j<=radius;j++){
    const dx=i*pitch,dz=j*pitch,m=Math.hypot(dx,dz)
    if(m>max||!m)continue
    const diff=Math.atan2(dz,dx)-at
    const a=Math.atan2(Math.sin(diff),Math.cos(diff)),k=Math.log(m/d)
    if(Math.abs(a)<=3*prior.angle_rad&&Math.abs(k)<=3*prior.speed_log)
      options.push({dx,dz,d:m,a,k})
  }
  // A displacement below a cell edge need not reach a new cell. Test
  // the unquantised step against the original collision engine as well.
  if(d<pitch)options.push({dx:x,dz:z,d,a:0,k:0})
  return options
}

export function bank(grid,cert,propose=moves,rescue=null){
  return class SurfaceBank {
    constructor(map,origin,prior,probe){
      this.prior=prior
      this.probe=probe
      if(!cert.tread && !cert.local.length)this.legacy=new Consensus(map,origin,prior,probe)
      this.lifts=map.links.filter(l=>l.eligible && l.directionKnown && l.kind==='elevator')
      this.output={point:origin.point.slice(),floor:origin.floor,paid:origin.paid}
      this.originY=origin.point[1]
      this.ms=-500
      this.recent=[]
      this.confirmed=0
      this.beam=[]
      const i=grid.nearest(origin.point,.34)
      if(i>=0&&grid.floor(i)===origin.floor&&distance(origin.point,grid.xyz(i))<=grid.pitch*.75&&
        Math.abs(grid.xyz(i)[1]-origin.point[1])<=.30) {
        this.beam=[{w:{i,point:grid.xyz(i),paid:origin.paid?0:-1,arrived:false},
          a:0,k:0,cost:0,travel:0,events:[],key:'',floor:origin.floor,paid:origin.paid}]
      }
    }
    // A lift is a distinct latent motion, never a free jump to a different
    // landing. Require a legal flat approach and sustained monotone pressure.
    elevator(p,h,next){
      if(p.flight||p.gate)return
      const rise=h-p.w.point[1]
      for(const l of p.ride?[p.ride.link]:this.lifts){
        const a=l.from,b=l.to,dy=b.point[1]-a.point[1]
        if(a.floor!==p.floor||a.paid!==p.paid||Math.abs(a.point[1]-p.w.point[1])>.30 ||
          Math.sign(rise)!==Math.sign(dy)||Math.abs(h-a.point[1])>Math.abs(dy)+.30)continue
        const previous=p.ride
        if(!previous){
          const gap=distance(p.w.point,a.point)
          if(gap>.65)continue
          const q=this.probe({point:p.w.point,floor:p.floor,paid:p.paid},[a.point])
          if(!q||q.paid!==p.paid||q.crossings||distance(q.point,a.point)>.025)continue
        }else if((h-previous.h)*Math.sign(dy)<-.30)continue
        const count=(previous?.count??0)+1
        if(Math.abs(h-b.point[1])>.30||count<3){
          next({...p,ride:{link:l,h,count}})
          continue
        }
        if(!validateExit(this.probe,l,[]))continue
        const i=grid.nearest(b.point,.34)
        if(i<0||grid.floor(i)!==b.floor)continue
        const arrival={...p,w:{...p.w,i,point:grid.xyz(i)},floor:b.floor,arrival:l,
          ride:null,travel:0,landing:{id:l.directionId,link:l}}
        next(arrival)
      }
    }
    // A rejection code is for offline diagnostics only. It never feeds back into the state.
    extend(p,v,h,next){
      const {dx,dz,d,a,k}=v
      if(p.ride || (d===0&&Math.abs(h-p.w.point[1])>.30)){
        if(!d)this.elevator(p,h,next)
        return d?'movingCabin':'stationaryHeight'
      }
      const prior=this.prior
      // A phone's yaw/stride bias can persist for several steps. Use the
      // original five-tick stability interval for the random walk prior,
      // instead of independently charging the full bias on every sample.
      const memory=p.travel>0?5:1
      // Heavy-tailed random walk: one unexpected change of handset
      // attitude must not permanently remove all geometrically legal poses.
      const r=d?memory*(sq((a-p.a)/prior.angle_rad)+sq((k-p.k)/prior.speed_log)):0
      const innovation=6*Math.log1p(r/4)
      const start=p.w,n=Math.ceil(d/(grid.pitch*.34))
      let w=start,flight=p.flight,changes=0,levels=0
      for(let j=0;j<n;j++){
        const q=grid.walk(w,dx/n,dz/n,d/n)
        if(q.transferred||grid.manualRun?.[q.i]||
          Math.hypot(q.point[0]-w.point[0]-dx/n,q.point[2]-w.point[2]-dz/n)>.001)return 'engine'
        const dy=q.point[1]-w.point[1]
        if(Math.abs(dy)>.005){
          if(p.gate||p.landing||!cert.tread||!(cert.tread(q.i)||cert.tread(w.i)))return 'unverifiedStep'
          flight??={sign:Math.sign(dy),from:w.point[1],steps:0}
          if(flight.sign!==Math.sign(dy))return 'stairDirection'
          flight={...flight,steps:flight.steps+1}
        }
        if((q.paid>=0)!==(w.paid>=0))changes++
        if(grid.floor(q.i)!==grid.floor(w.i))levels++
        w=q
      }
      const err=w.point[1]-h
      if(Math.abs(err)>.30)return 'height'
      if(changes>1||levels>1)return 'multipleBoundaries'
      const floor=grid.floor(w.i)
      const penalty=d? (sq(a/prior.angle_rad)+sq(k/prior.speed_log))/memory:0
      let q={...p,w,flight,travel:p.travel+d,a:d?(a+p.a)/2:p.a,k:d?(k+p.k)/2:p.k,
        cost:p.cost+.5*(innovation+penalty+sq(err/.15))}
      if(p.landing&&stable(this.recent)){
        q=stamp(q,p.landing)
        q.landing=null
      }
      if(changes){
        if(flight||p.gate||q.landing)return 'pendingFacility'
        const link=cert.crossing(start,w,p.arrival)
        if(!link||link.from.floor!==p.floor||levels!==Number(!!link.labelOnly))return 'fareRule'
        q.gate={link,at:w.point.slice(),lag:Math.max(.65,p.travel*(Math.exp(2*prior.speed_log)-1))}
      }else if(levels&&!flight)return 'floorChange'
      if(flight && flight.steps>=2 && (h-flight.from)*flight.sign>=1.5 &&
          stable(this.recent) && cert.tread.terminal(w.point[1],flight.sign) &&
          (signedLevel(floor)-signedLevel(p.floor))*flight.sign>0) {
        const id=flight.sign>0?'stairs-up':'stairs-down'
        q=stamp({...q,flight:null,floor,travel:0},{id,movement:id})
      }
      if(q.gate && distance(w.point,q.gate.at)>q.gate.lag && stable(this.recent)){
        const link=q.gate.link
        if(link.to.floor!==floor||link.to.paid!==(w.paid>=0))return 'gateExit'
        q=stamp({...q,gate:null,floor,paid:link.to.paid,travel:0},{id:link.directionId,link})
      }
      next(q)
    }
    step(sample){
      const {ms,pressure,delta}=sample
      if(ms!==this.ms+500||delta.length!==2||!delta.every(Number.isFinite)||Math.hypot(...delta)>1.5)
        throw Error('Invalid sensor sample')
      this.ms=ms
      if(this.legacy)return this.legacy.step(sample)
      const pending=()=>({...this.output,ms,pending:true,event:null,beam:this.beam.length})
      if(!valid(pressure)){this.beam=[];return pending()}
      if(!this.beam.length)return pending()
      this.first??=pressure
      if(!this.moved){
        if(Math.hypot(...delta)>0 || Math.abs(8434.5*Math.log(pressure/this.first))>.30)this.moved=true
        else{
          this.n=(this.n??0)+1
          this.first+=(pressure-this.first)/this.n
        }
      }
      const h=this.originY-8434.5*Math.log(pressure/this.first)
      this.recent.push(h)
      if(this.recent.length>5)this.recent.shift()
      const children=new Map()
      const add=p=>{
        const k=[p.w.i,p.w.paid,p.key,p.gate?.link.directionId,p.ride?.link.directionId,
          p.landing?.id,p.flight?.sign].join('/')
        if(!children.has(k)||p.cost<children.get(k).cost)children.set(k,p)
      }
      const options=propose(delta,grid.pitch,this.prior)
      for(const p of this.beam)for(const v of options)this.extend(p,v,h,add)
      if(!children.size&&rescue){
        const extra=rescue(delta,grid.pitch,this.prior)
        for(const p of this.beam)for(const v of extra)this.extend(p,v,h,add)
      }
      const ranked=[...children.values()].sort((a,b)=>a.cost-b.cost)
      if(!ranked.length){this.beam=[];return pending()}
      const best=ranked[0]
      const top=best.cost
      this.beam=ranked.slice(0,width)
      for(const q of this.beam)q.cost-=top
      // Do not average coordinates through a wall. Require agreement of
      // plausible pose, floor, paid state and ordered past events.
      const agrees=q=>!hold(q)&&!q.landing&&group(q)===group(best)&&distance(q.w.point,best.w.point)<=2.5
      let mass=0,support=0
      for(const q of this.beam){
        const weight=Math.exp(-q.cost)
        mass+=weight
        if(agrees(q))support+=weight
      }
      if(!agrees(best)||support<.8*mass)return pending()
      const action=best.events[this.confirmed]
      if(action){
        const n=this.confirmed++
        this.beam=this.beam.filter(q=>q.events[n]?.id===action.id)
      }
      this.output={point:best.w.point.slice(),floor:best.floor,paid:best.paid}
      return {...this.output,ms,pending:false,event:action?.link??null,movement:action?.movement,
        beam:this.beam.length,support:support/mass}
    }
  }
}
