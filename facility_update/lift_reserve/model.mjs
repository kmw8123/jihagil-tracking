// A reserve for a stop reached on a valid corridor, not a nearest-door query.
// The regular filter remains the only producer of location, gate and landing events.
import {turn} from '../corridor_turn/model.mjs'
import {choices} from '../corridor_graph/model.mjs'
import {dot,norm} from '../surface.mjs'

const aligned=(a,d)=>a&&dot(a,d)>=Math.SQRT1_2*norm(d)
const level=(p,n)=>n.floor===p.floor&&n.paid===p.paid&&Math.abs(n.point[1]-p.point[1])<.35
const flat=(p,e)=>e.kind==='walk'&&e.len>0&&e.axis&&level(p,e.a)&&level(p,e.b)
function licensed(p,e){
  const l=e.link
  return e.kind==='elevator'&&l?.eligible&&l.directionKnown&&!l.simulationOnly&&!l.observationOnly&&
    l.directionId!=null&&e.a.paid===p.paid&&e.b.paid===p.paid&&e.b.floor!==p.floor&&
    Math.abs(e.b.point[1]-e.a.point[1])>=1.5
}
// Bound legal path length, not Euclidean distance.
export function doors(graph,p,heading,over=false){
  if(p.arrival||p.lift||p.cross||p.queue.length||(!p.node&&p.arc?.kind!=='walk')||
      !Number.isFinite(p.since)||norm(heading)<.1)return []
  const sd=p.speedSD*Math.sqrt(5.4*p.since)
  if(!(sd>0))return []
  const limit=Math.min(10,3*sd),hits=[],cache=new Map()
  function visit(n,d,sign){
    const id=sign+'/'+n.id
    if(d>limit||d>=(cache.get(id)??Infinity)||!level(p,n))return
    cache.set(id,d)
    const edges=graph.next(n)
    for(const e of edges){
      if(licensed(p,e))hits.push({p,e,d,sign,sd})
    }
    for(const e of edges){
      if(!flat(p,e)||!aligned(e.axis,sign>0?heading:heading.map(x=>-x)))continue
      if(sign<0&&!e.back)continue
      visit(e.b,d+e.len,sign)
    }
  }
  if(p.node){
    visit(p.node,0,1)
    if(over)visit(p.node,0,-1)
  }else for(const [e,s] of choices(graph,p)){
    if(!flat(p,e))continue
    if(aligned(e.axis,heading))visit(e.b,e.len-s,1)
    if(over&&e.back&&aligned(e.axis,heading.map(x=>-x)))visit(e.b,e.len-s,-1)
  }
  return hits
}
export function support(graph,beam,heading,over,initial){
  const list=[]
  let total=0
  for(const p of beam){
    const w=Math.exp(-p.cost)
    total+=w
    if(Math.abs(initial-p.point[1])>.35||w<1e-6)continue
    const best=new Map()
    for(const obj of doors(graph,p,heading,over)){
      const k=obj.e.link.directionId
      if(!best.has(k)||best.get(k).d>obj.d)best.set(k,obj)
    }
    list.push(...best.values())
  }
  return {list,total}
}

export function choose({list,total},height,delta,graph){
  if(height.length<4||height.length>120||!height.every(Number.isFinite)||norm(delta)<.10)return
  const y=height.at(-1)
  const group=new Map()
  for(const item of list){
    const {e,p,d,sd}=item
    const sign=Math.sign(e.b.point[1]-e.a.point[1])
    const start=e.a.point[1]
    if(Math.abs(y-e.b.point[1])>.4)continue
    let peak=0,rises=0
    for(const v of height){
      const h=sign*(v-start)
      if(h<peak-.48){rises=0;break}
      if(h>peak+.06)rises++
      peak=Math.max(h,peak)
    }
    if(rises<2)continue
    const key=JSON.stringify([p.key,e.link.directionId])
    const a=group.get(key)??{item,weight:0,penalty:Infinity}
    a.weight+=Math.exp(-p.cost)
    const penalty=p.cost+.5*(d/sd)**2
    if(penalty<a.penalty){a.item=item;a.penalty=penalty}
    group.set(key,a)
  }
  if(group.size!==1)return
  const s=[...group.values()][0]
  if(!(total>0&&s.weight>=.80*total))return
  const dest=s.item.e.b
  if(!graph.next(dest).some(e=>flat(dest,e)&&aligned(e.axis,delta)))return
  return s.item
}
const valid=x=>x.delta?.length===2&&x.delta.every(Number.isFinite)&&norm(x.delta)<=1.500001&&
  Number.isFinite(x.pressure)&&x.pressure>=250&&x.pressure<=1150

export function reserve(input,over=false){
  const tracker=turn(input)
  let recent=[],stop=null
  const attempts=[]
  return {
    attempts,
    get beam(){return tracker.beam},
    step({ms,delta,pressure}){
      if(ms!==tracker.clock+500)throw Error('Nonconsecutive inputs')
      const x={ms,delta,pressure}
      if(!valid(x)){
        recent=[];stop=null
        return tracker.step(x)
      }
      if(norm(delta)<1e-8){
        if(!stop&&tracker.beam.length&&recent.length){
          const heading=recent.reduce((v,d)=>[v[0]+d[0],v[1]+d[1]],[0,0])
          stop={...support(input.graph,tracker.beam,heading,over,tracker.h.at(-1)),heights:[]}
        }
        if(stop){
          if(stop.heights.length>=120){stop=null;recent=[]}
          else stop.heights.push(tracker.height-8434.5*Math.log(pressure/tracker.ref))
        }
        const out=tracker.step(x)
        if(out.event){stop=null;recent=[]}
        return out
      }
      if(stop){
        if(!tracker.beam.length){
          const found=choose(stop,stop.heights,delta,input.graph)
          if(found){
            const {p,e,sign,d}=found
            // An unconfirmed landing, never a finished event. The pinned
            // filter still checks pressure stability and the outgoing walk.
            tracker.beam=[{...p,node:e.b,arc:null,point:e.b.point,floor:e.b.floor,s:0,
              lift:null,angle:0,cost:0,arrival:e.link}]
            tracker.h=stop.heights.slice(-4)
            attempts.push({ms,sign,d,id:e.link.directionId})
          }
        }
        stop=null;recent=[]
      }
      recent.push(delta.slice())
      if(recent.length>3)recent.shift()
      return tracker.step(x)
    }
  }
}
export const forward=input=>reserve(input)
export const both=input=>reserve(input,true)
