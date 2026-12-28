import {distance} from '../surface.mjs'
const planar=p=>!!p&&!p.cross&&!p.arrival&&!p.lift&&(p.node||p.arc?.kind==='walk')
const valid=(p,e)=>e.kind==='walk'&&e.axis&&e.len>0&&e.a.paid===p.paid&&e.b.paid===p.paid&&
    e.a.floor===p.floor&&e.b.floor===p.floor
const same=(u,v)=>u.floor===v.floor&&u.paid===v.paid&&u.key===v.key
function oriented(p){
  if(p.node)return []
  const {arc:e,s}=p
  return e.back?[[e,s],[e.back,e.len-s]]:[[e,s]]
}
const length=seg=>seg.to-seg.from
const entry=(e,from=0,to=e.len)=>({e,from,to})

// A bounded directed shortest walk between *positions*, including the
// residual length on each end. Only arcs checked by corridor_graph qualify.
export function path(graph,a,b,limit=10){
  if(!planar(a)||!planar(b)||!same(a,b)||distance(a.point,b.point)>limit+1e-7)return
  const start=oriented(a),end=oriented(b)
  let answer,cap=limit
  function accept(parts,d){
    if(d>cap||answer&&d>=cap)return
    cap=d;answer={parts,d}
  }
  for(const [e,u] of start)for(const [f,v] of end){
    if(e===f&&v>=u&&valid(a,e))accept([entry(e,u,v)],v-u)
  }
  if(answer)return answer
  const seen=new Map(),queue=[]
  const push=(node,d,parts)=>{
    if(d>cap||d>=(seen.get(node.id)??Infinity))return
    seen.set(node.id,d)
    queue.push({node,d,parts})
  }
  if(a.node)push(a.node,0,[])
  for(const [e,s] of start)if(valid(a,e))push(e.b,e.len-s,[entry(e,s)])
  while(queue.length){
    queue.sort((x,y)=>y.d-x.d)
    const {node,d,parts}=queue.pop()
    if(d>cap||d>seen.get(node.id))continue
    if(node===b.node)accept(parts,d)
    for(const [e,s] of end)if(node===e.a&&valid(a,e))accept([...parts,entry(e,0,s)],d+s)
    for(const e of graph.next(node)){
      if(valid(a,e)&&d+e.len<=cap)push(e.b,d+e.len,[...parts,entry(e)])
    }
  }
  return answer
}
export function locate(p,e,s){
  const n=s<1e-8?e.a:s>=e.len-1e-8?e.b:null
  if(n)return {...p,arc:null,node:n,s:0,point:n.point}
  return {...p,arc:e,node:null,s,point:e.a.point.map((x,j)=>x+(e.b.point[j]-x)*(s/e.len))}
}
export function walk(p,route,budget){
  let left=Math.min(route.d,budget)
  for(const seg of route.parts){
    if(left<=length(seg)+1e-8)return locate(p,seg.e,seg.from+left)
    left-=length(seg)
  }
  return p
}

export function median(beam){
  const p=beam[0]
  if(!planar(p)||!p.arc||!valid(p,p.arc))return p
  const sameArc=[]
  let mass=0,agree=0
  for(const v of beam){
    const w=Math.exp(p.cost-v.cost)
    mass+=w
    if(!v.arc||!planar(v)||!same(p,v)||v.arc!==p.arc&&v.arc!==p.arc.back)continue
    const s=v.arc===p.arc?v.s:p.arc.len-v.s
    if(Math.abs(s-p.s)>2.5)continue
    sameArc.push({s,w})
    agree+=w
  }
  if(agree<.8*mass||!agree)return p
  let upto=0
  for(const v of sameArc.sort((a,b)=>a.s-b.s)){
    upto+=v.w
    if(upto>=agree*.5)return locate(p,p.arc,v.s)
  }
  return p
}

export function follow(graph,prior,desired,limit=1.49){
  if(!prior||!planar(desired)||!planar(prior)||!same(prior,desired))return desired
  const route=path(graph,prior,desired)
  if(!route||route.d<=limit)return desired
  return walk(prior,route,limit)
}
// This layer cannot emit an event, change its time, vote for another
// floor, suppress failure, or feed suggested coordinates into the model.
export function display(graph){
  let raw=null,mid=null
  return (q,beam)=>{
    if(q.pending){
      raw=mid=null
      return {original:q,centre:q,limited:q,combined:q}
    }
    const top=beam[0],med=median(beam)
    if(!top||top.floor!==q.floor||top.paid!==q.paid||distance(q.point,top.point)>1e-6)
      throw Error('Unmatched display state')
    const point=p=>({...q,point:p.point.slice()})
    raw=follow(graph,raw,top)
    mid=follow(graph,mid,med)
    return {original:q,centre:point(med),limited:point(raw),combined:point(mid)}
  }
}
