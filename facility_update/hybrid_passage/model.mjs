import {norm} from '../surface.mjs'
import {choices} from '../corridor_graph/model.mjs'
import {passage} from '../joint_passage/model.mjs'

// Follow registered arcs from the candidate, never a radius through walls.
export function verticalNear(graph,p,limit=4){
  const costs=new Map(),stack=[]
  const visit=(v,d)=>{
    if(d>limit||d>=(costs.get(v)??Infinity))return
    costs.set(v,d)
    stack.push([v,d])
  }
  if(p.node)visit(p.node,0)
  else if(p.arc?.kind==='walk'){
    for(const [e,s] of choices(graph,p))visit(e.b,e.len-s)
  }else return true
  while(stack.length){
    const [v,d]=stack.pop()
    if(v.floor!==p.floor||v.paid!==p.paid)continue
    for(const e of graph.next(v)){
      if(e.kind==='walk')visit(e.b,d+e.len)
      else if(e.kind!=='gate')return true
    }
  }
  return false
}
const quiet=p=>p&&!p.cross&&!p.lift&&!p.arrival&&!p.queue.length&&(!!p.node||p.arc?.kind==='walk')
export function eligible(graph,beam){
  const b=beam[0]
  if(!quiet(b)||verticalNear(graph,b))return false
  let mass=0,ok=0
  for(const p of beam){
    const w=Math.exp(-p.cost)
    mass+=w
    if(quiet(p)&&p.floor===b.floor&&p.paid===b.paid&&p.key===b.key&&Math.abs(b.point[1]-p.point[1])<=.2)ok+=w
  }
  return ok>=.8*mass&&mass>0
}
export function adjustment(window,limit){
  if(window.length!==9)return 0
  const ordered=window.slice().sort((a,b)=>a-b)
  const error=ordered[4]
  if(!ordered.every(Number.isFinite)||ordered[8]-ordered[0]>limit||Math.abs(error)>1)return 0
  return Math.min(.04,Math.max(-.04,error/8))
}
export function reference(input,limit){
  if(!Number.isFinite(limit)||limit<=0)throw Error('Missing training limit')
  const t=passage(input),window=[]
  const diag={updates:0,resets:0,max_m:0}
  let start,base,offset=0,prevKey,n=0,moved=false
  return {diag,get beam(){return t.beam},get attempts(){return t.attempts},step({ms,pressure,delta}){
    const good=Number.isFinite(pressure)&&pressure>=250&&pressure<=1150
    const p=good?pressure*Math.exp(offset/8434.5):pressure
    const out=t.step({ms,pressure:p,delta})
    if(good){
      start??=pressure
      if(!moved&&norm(delta)<1e-8&&Math.abs(Math.log(pressure/start))*8434.5<=.30){
        start+=(pressure-start)/++n
      }else moved=true
    }
    const q=t.beam[0]
    if(!good||!norm(delta)||out.event||!eligible(input.graph,t.beam)){
      if(window.length)diag.resets++
      window.length=0
      prevKey=null
      return out
    }
    const key=JSON.stringify([q.floor,q.paid,q.key])
    if(key!==prevKey){window.length=0;prevKey=key}
    base=input.origin.point[1]-q.point[1]
    // Keep the absolute residuals in the window, not samples with different
    // historical offsets already subtracted.
    window.push(base-8434.5*Math.log(pressure/start))
    if(window.length>9)window.shift()
    const step=adjustment(window.map(v=>v-offset),limit)
    if(step){
      diag.updates++
      offset+=step
      diag.max_m=Math.max(diag.max_m,Math.abs(offset))
    }
    return out
  }}
}
