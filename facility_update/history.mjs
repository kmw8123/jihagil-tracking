import {Recovery} from './recovery.mjs'
import {distance,vector,norm,dot} from './surface.mjs'
const bank=l=>l.bankId??l.physicalId
export class History extends Recovery{
  // A turn can put the gate behind us before the speed margin has expired.
  // Retain only a past physical hit, and wait for enough subsequent travel.
  passage(r){
    if(!this.moves.length)return null
    const drift=this.moves.length
    const v=this.moves.at(-1).v
    if(!this.waiting){
      if(this.vertical||norm(v)<.05)return null
      const near=this.pool(true).filter(l=>l.eligible&&l.from.axis&&distance(this.p,l.center)<2&&
        dot(l.from.axis,v)>.91*norm(v))
      if(!near.length)return null
      const q=this.probe(this.origin,this.moves.map(m=>m.point))
      if(!q||q.crossings!==1||q.hits?.length!==1)return null
      const hit=q.hits[0]
      const pool=near.filter(l=>bank(l)===hit.bankId&&q.paid===l.to.paid)
      if(!hit.bankId||pool.length!==1)return null
      const link=pool[0],a=link.from.axis
      if(dot(vector(hit.point,q.point),a)<.2)return null
      const past=this.moves.slice(Math.max(0,hit.index-3),hit.index+1)
      const length=past.reduce((s,m)=>s+norm(m.v),0)
      if(length<.7||past.reduce((s,m)=>s+dot(m.v,a),0)<length*.9)return null
      const before=this.moves.slice(0,hit.index).reduce((s,m)=>s+norm(m.v),0)
      const start=this.moves[hit.index-1]?.point??this.origin.point
      const lag=Math.max(.65,(before+distance(start,hit.point))*(Math.exp(2*this.prior.speed_log)-1))
      this.waiting={link,lag,age:0,dist:distance(hit.point,q.point),point:q.point.slice()}
    }else{
      const w=this.waiting
      w.age++;w.dist+=norm(v)
      if(w.age>16||w.age>=drift||dot(vector(w.point,this.p),w.link.from.axis)<-.2){
        this.waiting=null
        return null
      }
    }
    const w=this.waiting
    if(w.dist<=w.lag)return null
    // Late fare confirmation, without rewriting the last positions.
    const tail=this.moves.slice(drift-w.age)
    const origin={point:w.point,floor:this.floor,paid:w.link.to.paid}
    const edge=tail.findIndex(q=>Math.abs(q.h)>.12)
    const flat=edge<0?tail:tail.slice(0,edge)
    const test=this.probe(origin,flat.map(m=>m.point))
    this.waiting=null
    if(!test||test.crossings||test.paid!==origin.paid)return null
    this.paid=origin.paid
    this.origin=origin
    this.moves=tail
    return {...r,event:w.link,paid:this.paid,late:true,weight:null}
  }
  retraced(r){
    if(!r.pending||this.broken||this.height.length<5||this.height.some(h=>Math.abs(h)>.12))return null
    const path=this.moves
    const begin=path.findIndex(q=>Math.abs(q.h)>.12)
    const end=path.findLastIndex(q=>Math.abs(q.h)>.12)+1
    if(begin<0||end<=begin||end>=path.length)return null
    const peak=path.slice(begin,end).reduce((a,b)=>Math.abs(a.h)>Math.abs(b.h)?a:b)
    const start=path[begin-1]?.point??this.origin.point
    const up=vector(start,peak.point),back=vector(peak.point,path[end].point)
    if(Math.abs(peak.h)<1.5||norm(up)<1.5||dot(up,back)>-.8*norm(up)*norm(back)||
       distance(start,path[end].point)>1.2)return null
    // The altitude and the path have returned. Nothing here authorizes
    // a reverse trip on a one-way escalator, or identifies a specific stair.
    const straight=this.probe(this.origin,[...path.slice(0,begin),...path.slice(end)].map(m=>m.point))
    if(!straight||straight.crossings||straight.paid!==this.paid)return null
    this.moves=[];this.height=[];this.vertical=false
    this.origin={point:this.p.slice(),floor:this.floor,paid:this.paid}
    return {...r,pending:false,levelReturn:true}
  }
  step(input){
    const r=super.step(input)
    if(r.event||r.rejoin||r.pulse){this.waiting=null;return r}
    const back=this.retraced(r)
    if(back){this.waiting=null;return back}
    return this.passage(r)??r
  }
}
