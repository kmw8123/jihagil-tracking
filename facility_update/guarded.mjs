import {FacilityFilter} from './model.mjs'
import {norm,dot,vector,distance} from './surface.mjs'

// Release a candidate only after allowing for uncertainty in distance.
// One distance prior for all stations, calibrated on other buildings.
export class Guarded extends FacilityFilter{
  gate(){
    const best=super.gate()
    if(!best)return null
    const movement=distance(this.origin.point,this.p)
    const centre=distance(this.origin.point,best.link.center)
    if(movement*Math.exp(-2*this.prior.speed_log)<=centre)return null
    return best
  }
  step(sample){
    const r=super.step(sample)
    if(!r.pending||this.broken||this.height.length<5||
        !this.height.every(h=>Math.abs(h)<=.12))return r
    const steps=this.moves
    const begin=steps.findIndex(s=>Math.abs(s.h)>.12)
    if(begin<0)return r
    let peak=begin
    for(let i=begin;i<steps.length;i++)if(Math.abs(steps[i].h)>Math.abs(steps[peak].h))peak=i
    const h=steps[peak].h
    if(Math.abs(h)<1.5)return r
    const a=steps[begin-1]?.point??this.origin.point
    const turn=steps[peak].point
    const out=vector(a,turn),back=vector(turn,this.p)
    const m=norm(out)
    if(m<1.5||dot(out,back)>-.65*m*m||distance(this.p,a)>1.2)return r
    const candidates=this.pool(false).filter(l=>l.kind!=='elevator'&&l.from.axis&&
      dot(l.from.axis,out)>.8*m&&Math.sign(l.to.point[1]-l.from.point[1])===Math.sign(h)&&
      Math.abs(l.to.point[1]-l.from.point[1])>Math.abs(h)+.35&&distance(a,l.from.point)<1.2)
    if(candidates.length!==1||!candidates[0].eligible)return r
    const match=candidates[0]
    if(!this.links.some(l=>l.eligible&&l.kind===match.kind&&l.from.floor===match.to.floor&&
       l.to.floor===match.from.floor&&l.to.paid===this.paid&&distance(l.from.point,match.to.point)<.1&&
       distance(l.to.point,match.from.point)<.1))return r
    const q=this.probe(this.origin,[...steps.slice(0,begin).map(s=>s.point),match.from.point])
    if(!q||q.crossings||q.paid!==this.paid)return r
    const correction=distance(this.p,q.point)
    this.p=q.point.slice();this.origin={floor:this.floor,paid:this.paid,point:q.point.slice()}
    this.moves=[];this.height=[];this.vertical=false
    return {...r,point:this.p.slice(),pending:false,rejoin:match,correction}
  }
}
