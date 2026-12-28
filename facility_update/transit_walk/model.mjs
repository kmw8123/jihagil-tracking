import assert from 'node:assert/strict'
import {supported,eligible,admissible,splitTransfer} from '../transit_graph_audit/grid.mjs'
import {conditions,certify,replay} from '../transit_contact/contact.mjs'
import {distance,vector,dot,turn} from '../surface.mjs'
import {axis} from '../maps/shared.mjs'
import {strictPC} from '../strict_probe.mjs'

const height=(g,i)=>g.cells[4*i+2]
const open=(g,i)=>i>=0&&!g.manualRun?.[i]&&!g.blockers.has(i)
const reciprocal=(g,i,d,j)=>g.links[4*j+(d^1)]===i&&!g.fare[4*i+d]&&!g.fare[4*j+(d^1)]
const group=(map,k,v)=>{if(!map.has(k))map.set(k,[]);map.get(k).push(v)}

export function flat(ctx,i,d){
  const {g,layer}=ctx
  const j=admissible(g,i,d)
  if(j<0||!open(g,j)||layer(i)!==layer(j))return -1
  if(g.data.transfer&&splitTransfer(g.data.transfer,g.xyz(i),g.xyz(j)))return -1
  return j
}
export function flatEdge(ctx,i,j){
  return [0,1,2,3].some(d=>ctx.g.links[4*i+d]===j&&flat(ctx,i,d)===j)
}
export function rawFlight(ctx,l){
  const {g,label,layer,zone,extra}=ctx
  if(!eligible(l)||!['stairs','escalator'].includes(l.kind)||!['up','down'].includes(l.direction)||
      l.from.paid!==l.to.paid||l.kind==='escalator'&&l.modelOperation!==l.direction)return null
  const a=supported(g,label,l.from),b=supported(g,label,l.to)
  if(a<0||b<0||a===b||g.floor(a)===g.floor(b)||label(a)===label(b)||
     !l.declaredFloors?.includes(g.floor(a))||!l.declaredFloors?.includes(g.floor(b)))return null
  const sign=l.direction==='up'?1:-1,paid=l.from.paid
  if((height(g,b)-height(g,a))*sign<=0||zone(a)!==paid||zone(b)!==paid)return null
  const origin=g.xyz(a),dir=axis(origin,g.xyz(b)),length=distance(origin,g.xyz(b))
  if(!dir||!l.from.axis||dot(dir,l.from.axis)<.98)return null
  const q=[a],prev=new Map([[a,a]])
  for(let k=0;k<q.length;k++){
    const i=q[k],t=dot(vector(origin,g.xyz(i)),dir)
    for(let d=0;d<4;d++){
      const j=g.links[4*i+d]
      if(!open(g,j)||prev.has(j)||!reciprocal(g,i,d,j)||g.wrongWay?.[4*i+d]||
         l.kind==='stairs'&&g.wrongWay?.[4*j+(d^1)]||zone(j)!==paid)continue
      if(!(layer(j)===layer(b)||layer(i)===layer(a)&&layer(j)===layer(a)))continue
      const dy=sign*(height(g,j)-height(g,i))
      if(dy<0||dy>340||dy>285&&!extra.has(Math.min(i,j)+'/'+Math.max(i,j)))continue
      const v=vector(origin,g.xyz(j))
      if(dot(v,dir)<=t+1e-7||dot(v,dir)>length+1e-5||Math.abs(turn(v,dir))>g.pitch+1e-5)continue
      prev.set(j,i)
      if(j===b){
        const path=[b]
        while(path.at(-1)!==a)path.push(prev.get(path.at(-1)))
        path.reverse()
        const actor={point:origin,i:a,paid:paid?0:-1,arrived:false}
        return replay(g,actor,path)?path:null
      }
      q.push(j)
    }
  }
  return null
}
function catalogue(edges){
  const from=new Map(),to=new Map(),memo=new Set()
  for(const e of edges){
    const tag=e.l.directionId+'|'+e.path.join('/')
    if(memo.has(tag))continue
    memo.add(tag)
    group(from,e.path[0],e)
    group(to,e.path.at(-1),e)
  }
  return {from,to,size:memo.size}
}
export function build(app,g,row){
  assert.ok(row.scene&&row.pinned&&row.station===g.data.station)
  const probe=strictPC(app,g,row)
  const label=i=>app.stationFloorLabel(row.station,g.floor(i),height(g,i)/1000,g.cells[4*i+1]*g.pitch)
  const tokens=new Uint16Array(g.data.count),codes=new Map()
  const layer=i=>{
    if(!tokens[i]){
      const s=g.floor(i)+'/'+label(i)
      if(!codes.has(s))codes.set(s,codes.size+1)
      tokens[i]=codes.get(s)
    }
    return tokens[i]
  }
  const all=row.links.filter(eligible),gates=[]
  for(const l of all)if(l.kind==='gate'){
    const i=supported(g,label,l.from),j=supported(g,label,l.to)
    if(i<0||j<0)continue
    const hit=probe(l.from,[l.to.point])
    if(hit?.hits.length===1&&hit.hits[0].bankId===l.bankId&&hit.paid===l.to.paid&&
        distance(hit.point,l.to.point)<.001)gates.push({l,i,j,valid:true})
  }
  const ctx={...conditions(g,{label,gates}),probe,layer,gates,
    lifts:all.filter(l=>l.kind==='elevator')}
  const raw=[],newEdges=[],stairs=new Map()
  for(const l of all)if(['stairs','escalator'].includes(l.kind)){
    const path=rawFlight(ctx,l)
    if(path)raw.push({path,l})
    if(l.kind==='stairs')group(stairs,l.physicalId,l)
  }
  for(const pair of stairs.values()){
    const up=pair.find(e=>e.direction==='up'),down=pair.find(e=>e.direction==='down')
    const cert=certify(ctx,up,down)
    if(cert.reason==='certified'){
      newEdges.push({l:up,path:cert.ascent.stairs},{l:down,path:cert.descent.stairs})
    }
  }
  ctx.initial=catalogue(raw)
  ctx.expanded=catalogue([...raw,...newEdges])
  return ctx
}

// Build an in-memory tree from the gate outwards. A pre-payment tree
// follows registered stair and escalator directions backwards for search
// only. Reconstructed paths are always replayed in the original direction.
export function explore(ctx,bankCell,paid,graph){
  const {g,zone}=ctx,edges=paid?graph.from:graph.to
  if(!open(g,bankCell)||zone(bankCell)!==paid)return null
  const n=g.data.count,parent=new Int32Array(n).fill(-1),q=new Int32Array(n),legs=new Map()
  const base=new Int16Array(n)
  parent[bankCell]=bankCell;q[0]=bankCell;base[bankCell]=height(g,bankCell)
  let size=1
  for(let pos=0;pos<size;pos++){
    const i=q[pos]
    for(let d=0;d<4;d++){
      const j=g.links[4*i+d]
      if(j<0||parent[j]>=0||ctx.avoidFlat?.has(j)||Math.abs(height(g,j)-base[i])>300||zone(j)!==paid||flat(ctx,i,d)!==j)continue
      parent[j]=i;base[j]=base[i];q[size++]=j
    }
    for(const arc of edges.get(i)??[]){
      if(arc.l.from.paid!==paid||!['stairs','escalator'].includes(arc.l.kind))continue
      const j=paid?arc.path.at(-1):arc.path[0]
      if(parent[j]>=0||zone(j)!==paid)continue
      parent[j]=i;legs.set(j,arc);base[j]=height(g,j);q[size++]=j
    }
  }
  return dest=>{
    if(dest<0||parent[dest]<0)return null
    const steps=[dest],arcs=[]
    for(let i=dest;i!==bankCell;i=parent[i]){
      const leg=legs.get(i)
      if(leg){
        arcs.push(leg)
        const path=paid?leg.path.slice().reverse():leg.path
        steps.push(...path.slice(1))
      }else steps.push(parent[i])
    }
    if(paid){steps.reverse();arcs.reverse()}
    return {steps,arcs}
  }
}

export function side(ctx,bankCell,paid,targets,graph){
  const result=new Map()
  const find=explore(ctx,bankCell,paid,graph)
  for(const x of targets)result.set(x,find?.(x)??null)
  return result
}
export function lane(nav){
  const path=[nav.before]
  if(nav.before<0||nav.after<0)return null
  while(path.at(-1)!==nav.after&&path.length<=100){
    const i=nav.across[path.at(-1)]
    if(i<0||path.includes(i))return null
    path.push(i)
  }
  return path.at(-1)===nav.after?path:null
}
export function assemble(pre,cross,post){
  if(!pre||!post||!cross||pre.steps.at(-1)!==cross[0]||cross.at(-1)!==post.steps[0])return null
  const path=[...pre.steps,...cross.slice(1),...post.steps.slice(1)]
  if(new Set(path).size!==path.length)return null
  return {path,pre:pre.arcs,post:post.arcs}
}
