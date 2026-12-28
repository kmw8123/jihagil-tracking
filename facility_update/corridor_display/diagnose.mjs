// Evaluation only. Never passed to a filter or the display adapter.
import assert from 'node:assert/strict'
import {distance,dot,norm,vector} from '../surface.mjs'
import {locate,path} from './model.mjs'
import {sum} from '../direction_audit/run.mjs'
const bump=(obj,key)=>obj[key]=(obj[key]??0)+1
function index(graph,origin){
  const queue=graph.at(origin).slice(),seen=new Set(),segments=[]
  for(const n of queue){
    if(seen.has(n.id))continue
    seen.add(n.id)
    for(const e of graph.next(n)){
      queue.push(e.b)
      if(e.kind==='walk'&&e.axis)segments.push(e)
    }
  }
  return segments
}
const grid=new WeakMap()
function covers(e,truth){
  if(!e?.axis||e.kind!=='walk'||e.a.floor!==truth.floor||e.a.paid!==truth.paid)return
  const s=Math.max(0,Math.min(e.len,dot(vector(e.a.point,truth.point),e.axis)))
  const q=locate(truth,e,s)
  if(distance(q.point,truth.point)<=.12)return q
}
function type(graph,origin,top,centre){
  if(top.paid!==centre.paid)return 'zone'
  if(top.arc&&top.arc.kind!=='walk')return 'transition'
  if(covers(top.arc,centre)||top.node&&graph.next(top.node).some(e=>covers(e,centre)))return 'same'
  if(!grid.has(graph))grid.set(graph,index(graph,origin))
  let supported=false,best
  for(const e of grid.get(graph)){
    const hit=covers(e,centre)
    if(!hit)continue
    supported=true
    const route=path(graph,top,{...hit,key:top.key},25)
    if(route&&(!best||route.d<best.d))best=route
  }
  if(!supported)return 'unregistered'
  if(!best)return 'separateOrFar'
  const d=distance(top.point,centre.point)
  if(best.d<=d+.12)return 'straightExtension'
  return 'differentSpan'
}
function sign(x,p,c){
  if(!p||p.floor!==c.floor)return 'noDirection'
  const v=vector(p.point,c.point),n=norm(v)
  if(n<.05)return 'noDirection'
  const diff=vector(c.point,x.point)
  const a=dot(v,diff)/(n*norm(diff))
  return a>=Math.SQRT1_2?'ahead':a<=-Math.SQRT1_2?'behind':'lateral'
}
export const scores=()=>({ticks:{},shape:{},direction:{},rank:{},since:{},jumps:{}})
const hit=(x,y)=>!x.pending&&x.floor===y.floor&&distance(x.point,y.point)<=5
function group(q,beam,row,i,r,stats,since){
  const original=q.original,p=beam[0],t=stats.ticks
  if(!r||original.pending)return
  bump(t,'displayed')
  if(original.floor!==r.floor)return
  const d=distance(r.point,original.point)
  if(d<=5)return
  const ref=row.truth[i]
  assert.ok(ref)
  const shape=type(row.graph,row.origin,p,ref)
  bump(stats.shape,shape)
  bump(stats.direction,sign(original,row.truth[i-1],ref))
  const candidates=beam.filter(v=>v.floor===r.floor&&v.paid===r.paid&&distance(v.point,r.point)<=5)
  const visible=candidates.filter(v=>!v.lift&&!v.arrival&&!v.cross&&!v.queue.length)
  bump(stats.rank,!candidates.length?'none':!visible.length?'unsettled':
     visible.some(v=>v.cost<=p.cost+Math.log(10))?'competitive':'downweighted')
  bump(stats.since,since<=10?'upTo5s':since<=40?'upTo20s':since<=120?'upTo60s':'over60s')
  sum(t,{wrongXY:1,over10:+(d>10),over20:+(d>20),same3:+candidates.some(v=>distance(v.point,r.point)<=3)})
  for(const name of Object.keys(q))bump(t,name+(hit(q[name],r)?'Recovered':'Unchanged'))
}

export function observe(stats,row,shifted,i,beam,since,q,priorTop,prior){
  const orig=q.original
  group(q,beam,row,i,shifted.truth[i],stats,since)
  if(orig.pending||!prior||prior.pending||prior.floor!==orig.floor)return
  bump(stats.jumps,'pairs')
  if(distance(prior.point,orig.point)<=1.5)return
  bump(stats.jumps,'large')
  const route=path(row.graph,priorTop,beam[0],10)
  const old=priorTop.arc,now=beam[0].arc
  const category=route?(old&&now&&(old===now||old===now.back)?'oneSpan':'linked'):
    prior.paid!==orig.paid||priorTop.key!==beam[0].key?'event':
    old&&old.kind!=='walk'||now&&now.kind!=='walk'?'device':'farOrDisconnected'
  bump(stats.jumps,category)
  const r=shifted.truth[i]
  bump(stats.jumps,!r?'noRef':hit(orig,r)?'inside':'outside')
}
