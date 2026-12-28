import {continuous} from '../core_recovery/model.mjs'
import {distance} from '../surface.mjs'

// Consume at most one micrometre of round-off through the real animation.
// If the engine does not actually reach its endpoint, keep the old state.
export function finish(animate,ride,dt,input,frame,length){
  if(frame.done||frame.t<=ride.t||(1-frame.t)*length>1e-6)return frame
  const target=ride.s.points.at(-1)
  const gap=p=>Math.hypot(...p.map((x,i)=>x-target[i]))
  if(gap(frame.p)>1e-6)return frame
  const end=animate(ride,dt+1e-6/3,input)
  return end.done&&gap(end.p)<1e-8?end:frame
}

// Save an inferred crossing, never an externally supplied itinerary.
// A floor transition without a matching registered flight is insufficient.
export function receipt(p,q,clock,h){
  let mark=p.arrivalMark
  if(p.level!==q.level){
    mark=null
    const links=p.openFlight?.flights?.filter(l=>l.kind==='stairs'&&l.eligible&&l.directionKnown&&
      l.from.floor===p.level&&l.to.floor===q.level&&l.to.paid===(q.w.paid>=0)&&
      distance(l.to.point,q.w.point)<=.3&&Math.abs(l.to.point[1]-q.w.point[1])<=.30)??[]
    if(links.length===1)mark={link:links[0],clock}
  }
  if(!mark)return q.arrivalMark?{...q,arrivalMark:null}:q
  const {link:l}=mark
  if(clock-mark.clock>3000||q.w.paid!==p.w.paid||q.level!==l.to.floor||
     q.events.length!==p.events.length||q.gate||q.ride||q.transit||q.hold||
     Math.abs(l.to.point[1]-q.w.point[1])>.3)return {...q,arrivalMark:null}
  if(h.length===4&&h.every(y=>Math.abs(y-l.to.point[1])<=.3)&&
      Math.max(...h)-Math.min(...h)<.45&&Math.abs(h[3]-h[0])<.24){
    return {...q,openFlight:null,arrivalMark:null,y:q.w.point[1],
      key:q.key+'|'+l.directionId,events:[...q.events,l]}
  }
  return {...q,arrivalMark:mark}
}
export function tracker(input,raw=true){
  const t=continuous(input,raw)
  const move=t.t.move
  t.t.move=function(p,v,h,add){
    return move.call(this,p,v,h,q=>add(receipt(p,q,this.clock,this.h)))
  }
  return t
}
