import {distance,signedLevel} from '../surface.mjs'
import {advance} from '../residual/model.mjs'

const offsets=[[0,0],[-1,0],[1,0],[0,1],[0,-1],[-2,0],[2,0]]
const sq=x=>x*x
const paid=w=>w.paid>=0
const point=(w,grid)=>({point:w.point,floor:grid.level(w.i),paid:paid(w)})
const append=(s,link)=>({...s,key:s.key+'|'+link.directionId,events:[...s.events,link]})
const stable=h=>h.length===4&&Math.max(...h)-Math.min(...h)<.45&&Math.abs(h[3]-h[0])<.24

export function proposals(delta,prior){
  const [x,z]=delta
  if(Math.hypot(x,z)<1e-8)return []
  return offsets.map(([a,k])=>{
    const angle=a*prior.angle_rad,c=Math.cos(angle)*Math.exp(k*prior.speed_log),
          s=Math.sin(angle)*Math.exp(k*prior.speed_log)
    return {x:x*c-z*s,z:x*s+z*c,a,k}
  })
}

export function walkGrid(grid,w,v){
  if(v.d<1e-8)return w
  const count=Math.ceil(v.d/grid.pitch)
  const dx=v.dx/count,dz=v.dz/count
  let crossings=0
  for(let j=0;j<count;j++){
    const q=grid.walk(w,dx,dz,v.d/count)
    if(grid.manualRun?.[q.i]||Math.abs(q.point[1]-w.point[1])>.30||
       Math.hypot(q.point[0]-w.point[0]-dx,q.point[2]-w.point[2]-dz)>.001)return null
    if(paid(w)!==paid(q)&&++crossings>1)return null
    w=q
  }
  return w
}
export function recogniseGate(grid,map,probe,from,to){
  const a=point(from,grid),b=point(to,grid)
  if(a.paid===b.paid||a.floor!==b.floor)return null
  const result=probe(a,[b.point])
  if(!result||result.paid!==b.paid||result.hits?.length!==1||!result.hits[0].bankId)return null
  const hits=map.links.filter(l=>l.kind==='gate'&&l.eligible&&l.directionKnown&&
    l.bankId===result.hits[0].bankId&&l.bankIndex===(a.paid?from.paid:to.paid)&&
    l.from.floor===a.floor&&l.to.floor===b.floor&&l.to.paid===b.paid&&l.from.paid===a.paid)
  return hits.length===1?hits[0]:null
}

export function terrain(grid){
  return class Terrain{
    constructor(map,origin,prior,probe){
      if(!map.pinned||!map.scene||!grid.level)throw Error('Unverified map')
      this.map=map;this.probe=probe;this.prior=prior
      this.origin=origin.point[1]
      this.clock=-500;this.h=[];this.events=0;this.n=0
      this.output={...origin,point:origin.point.slice()}
      this.lifts=map.links.filter(l=>l.kind==='elevator'&&l.eligible&&l.directionKnown)
      this.flights=map.links.filter(l=>l.kind==='stairs'||l.kind==='escalator')
      const i=grid.nearest(origin.point,.34)
      this.beam=[]
      if(i<0||grid.level(i)!==origin.floor||distance(grid.xyz(i),origin.point)>grid.pitch*.75||origin.paid)return
      const w={i,point:grid.xyz(i),paid:-1,arrived:false}
      this.beam.push({w,level:origin.floor,y:this.origin,rx:0,rz:0,a:0,k:0,events:[],cost:0,key:'',length:0})
    }
    cabin(p,h,add){
      if(p.gate||p.transit||p.openFlight)return
      const from=point(p.w,grid)
      for(const l of p.ride?[p.ride.l]:this.lifts){
        if(l.from.floor!==from.floor||l.from.paid!==from.paid||l.to.paid!==from.paid)continue
        const sign=Math.sign(l.to.point[1]-l.from.point[1])
        const rise=(h-l.from.point[1])*sign
        const target=(l.to.point[1]-h)*sign
        if(!sign||target<-.45)continue
        if(!p.ride){
          if(rise<.45||Math.abs(from.point[1]-l.from.point[1])>.30||distance(from.point,l.from.point)>1.5)continue
          const q=this.probe(from,[l.from.point])
          if(!q||q.crossings||q.paid!==from.paid||distance(q.point,l.from.point)>.03)continue
          if(this.flights.some(f=>f.from.floor===from.floor&&distance(f.from.point,l.from.point)<2.5&&
            Math.sign(f.to.point[1]-f.from.point[1])===sign))continue
        }else if((h-p.ride.h)*sign<-.45)continue
        const n=(p.ride?.n??0)+1
        if(n<4||Math.abs(target)>.30||!stable(this.h)){
          if(n<120)add({...p,ride:{l,n,h},cost:p.cost+(p.ride?0:1+sq(distance(from.point,l.from.point)))})
          continue
        }
        const i=grid.nearest(l.to.point,.34)
        if(i<0||grid.level(i)!==l.to.floor||distance(grid.xyz(i),l.to.point)>grid.pitch*.75||
           Math.abs(grid.xyz(i)[1]-l.to.point[1])>.30)continue
        const w={...p.w,i,point:grid.xyz(i)}
        add(append({...p,w,ride:null,level:l.to.floor,y:w.point[1],rx:0,rz:0,length:0},l))
      }
    }

    move(p,v,h,add,w=walkGrid(grid,p.w,v)){
      if(!w)return
      const dy=w.point[1]-h
      if(Math.abs(dy)>.45||(p.hold&&Math.abs(dy)>.30))return
      const level=grid.level(w.i)
      if(!level)return
      let q={...p,w,rx:v.rx,rz:v.rz,hold:Math.abs(dy)>.30,
        a:v.d ? .5*(v.a+p.a):p.a,k:v.d ? .5*(v.k+p.k):p.k,
        cost:p.cost+v.cost+.5*sq(dy/.18),length:p.length+v.d}
      if(paid(w)!==paid(p.w)){
        if(p.gate||q.hold)return
        const link=recogniseGate(grid,this.map,this.probe,p.w,w)
        if(!link)return
        q.gate={link,point:w.point,margin:Math.max(.65,Math.sqrt(q.length)*this.prior.speed_log*2)}
      }
      if(q.gate&&!q.hold&&distance(q.gate.point,w.point)>=q.gate.margin){
        const g=q.gate.link
        if(g.to.paid!==paid(w)||g.to.floor!==level)return
        q=append({...q,gate:null,length:0},g)
      }
      const delta=w.point[1]-p.y
      if(!q.openFlight&&Math.abs(delta)>.30){
        const flights=this.flights.filter(l=>l.from.floor===p.level&&l.from.paid===paid(w)&&
          distance(p.w.point,l.from.point)<1.5&&Math.sign(l.to.point[1]-l.from.point[1])===Math.sign(delta))
        q.openFlight={flights,y:p.y}
      }
      if(level!==p.level){
        const sign=Math.sign(signedLevel(level)-signedLevel(p.level))
        if(!sign||sign*delta<1.5||sign*(h-p.y)<1.5||q.hold){
          q.transit=true
        }else{
          q.level=level;q.transit=false
        }
      }else q.transit=false
      if(q.openFlight&&!q.hold&&!q.transit&&stable(this.h)){
        const matches=q.openFlight.flights.filter(l=>l.to.floor===q.level&&l.to.paid===paid(w)&&
          distance(l.to.point,w.point)<=1.5&&Math.abs(l.to.point[1]-w.point[1])<=.30)
        if(matches.length===1&&matches[0].eligible&&matches[0].directionKnown)q=append(q,matches[0])
        if(Math.abs(w.point[1]-q.openFlight.y)<.30||q.level!==p.level||matches.length||
           Math.abs(w.point[1]-q.openFlight.y)>=1.5){
          q.y=w.point[1];q.openFlight=null
        }
      }
      add(q)
    }

    step({ms,delta,pressure}){
      if(ms!==this.clock+500||delta.length!==2||!delta.every(Number.isFinite)||Math.hypot(...delta)>1.5)
        throw Error('Invalid sensor sample')
      this.clock=ms
      const pending=()=>({...this.output,ms,pending:true,event:null})
      if(!this.beam.length||!Number.isFinite(pressure)||pressure<=250||pressure>=1150){
        this.beam=[]
        return pending()
      }
      const cloud=proposals(delta,this.prior)
      this.ref??=pressure
      if(!this.moved){
        if(cloud.length||Math.abs(Math.log(pressure/this.ref))*8434.5>.30)this.moved=true
        else this.ref+=(pressure-this.ref)/++this.n
      }
      const h=this.origin-8434.5*Math.log(pressure/this.ref)
      this.h.push(h);if(this.h.length>4)this.h.shift()
      const candidates=new Map()
      const add=q=>{
        const k=[q.w.i,q.w.paid,q.w.transferred,q.level,q.key,q.ride?.l.directionId,q.gate?.link.directionId].join('/')
        if(!candidates.has(k)||candidates.get(k).cost>q.cost)candidates.set(k,q)
      }
      for(const p of this.beam){
        if(!cloud.length){
          this.cabin(p,h,add)
          if(!p.ride)this.move(p,{d:0,cost:0,rx:p.rx,rz:p.rz},h,add)
          continue
        }
        if(p.ride)continue
        const choices=new Map()
        for(const t of cloud){
          const v=(this.displace??advance)(t.x,t.z,p.rx,p.rz,grid.pitch)
          if(v.d>1.500001)continue
          const cost=.5*(sq(t.a-.7*p.a)+sq(t.k-.7*p.k))+.1*(sq(t.a)+sq(t.k))
          const k=Math.round(v.dx/grid.pitch)*128+Math.round(v.dz/grid.pitch)
          if(!choices.has(k)||choices.get(k).cost>cost)choices.set(k,{...v,cost,a:t.a,k:t.k})
        }
        for(const v of choices.values())this.move(p,v,h,add)
      }
      this.beam=[...candidates.values()].sort((a,b)=>a.cost-b.cost).slice(0,6)
      const best=this.beam[0]
      if(!best)return pending()
      const minimum=best.cost
      let mass=0,agree=0
      for(const q of this.beam){
        q.cost-=minimum
        const weight=Math.exp(-q.cost)
        mass+=weight
        if(!q.ride&&!q.gate&&!q.transit&&!q.hold&&q.key===best.key&&
           q.level===best.level&&paid(q.w)===paid(best.w)&&distance(q.w.point,best.w.point)<=2.5)agree+=weight
      }
      if(best.ride||best.hold||best.gate||best.transit||agree<.8*mass)return pending()
      const event=best.events[this.events]??null
      if(event){
        const pos=this.events++
        this.beam=this.beam.filter(q=>q.events[pos]?.directionId===event.directionId)
      }
      this.output=point(best.w,grid)
      return {...this.output,ms,pending:false,event}
    }
  }
}
