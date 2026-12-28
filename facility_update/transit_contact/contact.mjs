// In-memory certificates for existing, bidirectionally registered stairs.
// Never rewrite authored flight points or promote a recovered contact to a "straightProbe".
import {distance,vector,dot,turn} from '../surface.mjs'
import {axis} from '../maps/shared.mjs'
import {zones} from '../maps/pc.mjs'
import {splitTransfer,eligible,walk,search} from '../transit_graph_audit/grid.mjs'

const H=(g,i)=>g.cells[4*i+2]
const level=(g,i)=>g.floor(i)
const reverse=a=>a.slice().reverse()
const flat=65,standard=285,lim=340
const adjacent=(a,b)=>a?.length&&b?.length&&a.at(-1)===b[0]&&a.concat(b.slice(1))

function actor(g,i,bank,paid){
  return {i,point:g.xyz(i),paid:paid?bank:-1,arrived:false,transferred:false}
}
export function replay(g,w,path){
  if(!path.length||path[0]!==w.i||w.transferred)return null
  const paid=w.paid
  for(const i of path.slice(1)){
    const p=g.xyz(i),v=vector(w.point,p)
    if(Math.abs(Math.hypot(...v)-g.pitch)>1e-5||splitTransfer(g.data.transfer,w.point,p))return null
    w=g.walk(w,...v,g.pitch)
    if(w.i!==i||w.paid!==paid||w.transferred||distance(w.point,p)>.0001||
       Math.abs(w.point[1]-p[1])>.0001)return null
  }
  return w
}
export function conditions(g,c){
  const seeds=[]
  for(const {l,i,j,valid} of c.gates)if(valid&&!l.from.paid&&
    c.gates.some(q=>q.valid&&q.l.bankId===l.bankId&&q.i===j&&q.j===i)){
    seeds.push([i,false],[j,true])
  }
  const extra=new Set()
  for(const [a,b] of g.data.exceptions??[])extra.add(edge(a,b))
  return {label:c.label,zone:zones(g,seeds),g,extra}
}
const edge=(a,b)=>a<b?a+'/'+b:b+'/'+a
function open(ctx,i){
  const {g,zone,paid}=ctx
  return i>=0&&i<g.data.count&&!g.blockers.has(i)&&!g.manualRun?.[i]&&zone(i)===paid
}
export function next(ctx,i,d){
  const {g,extra,paid}=ctx
  const m=4*i+d,j=g.links[m],n=4*j+(d^1)
  if(!open(ctx,i)||!open(ctx,j)||g.links[n]!==i||g.fare[m]||g.fare[n]||
     g.wrongWay?.[m]||g.wrongWay?.[n])return -1
  const diff=Math.abs(H(g,i)-H(g,j))
  if(diff>lim||diff>standard&&!extra.has(edge(i,j)))return -1
  const dx=g.cells[4*j]-g.cells[4*i],dz=g.cells[4*j+1]-g.cells[4*i+1]
  const sign=(d%2===0?1:-1)
  if(dx!==(d<2?sign:0)||dz!==(d<2?0:sign))return -1
  if(!replay(g,actor(g,i,0,paid),[i,j])||!replay(g,actor(g,j,0,paid),[j,i]))return -1
  return j
}
function ordering(ctx,origin,dir,i){
  const {g}=ctx
  const offset=vector(g.xyz(origin),g.xyz(i))
  const ahead=dot(offset,dir),width=Math.abs(turn(offset,dir))
  return {ahead,width}
}
function forward(ctx,a,dir,i){
  const {g}=ctx,options=[]
  const p=ordering(ctx,a,dir,i)
  for(let d=0;d<4;d++){
    const j=g.links[4*i+d]
    if(j<0)continue
    const q=ordering(ctx,a,dir,j)
    if(q.ahead<=p.ahead+1e-7||q.width>g.pitch+.0001||next(ctx,i,d)!==j)continue
    options.push({j,...q})
  }
  return options.sort((x,y)=>x.width-y.width||y.ahead-x.ahead||x.j-y.j)
}
function chain(prev,j){
  const path=[j]
  while(prev.get(j)!==j){j=prev.get(j);path.push(j)}
  return path.reverse()
}
const match=(ctx,i,j)=>ctx.label(i)===ctx.label(j)&&level(ctx.g,i)===level(ctx.g,j)
export function spine(ctx,a,b,dir){
  const {g}=ctx
  if(!dir||level(g,a)===level(g,b)||ctx.label(a)===ctx.label(b)||H(g,b)<=H(g,a))return null
  const queue=[a],prev=new Map([[a,a]])
  for(let h=0;h<queue.length;h++){
    const i=queue[h]
    for(const {j,ahead} of forward(ctx,a,dir,i)){
      if(prev.has(j)||ahead>distance(g.xyz(a),g.xyz(b))+.0001||
         H(g,j)<H(g,i)||H(g,j)>H(g,b)||
         !(match(ctx,j,b)||match(ctx,i,a)&&match(ctx,j,a)))continue
      prev.set(j,i)
      if(j===b)return chain(prev,b)
      queue.push(j)
    }
  }
  return null
}
// Only proceed outward from an endpoint, never sideways to another flight.
// The flat continuation is a witness, not a replacement for the stair.
function apron(ctx,i,dir){
  const {g}=ctx,base=H(g,i),queue=[i],prev=new Map([[i,i]])
  for(let h=0;h<queue.length;h++){
    const u=queue[h]
    for(const {j,ahead} of forward(ctx,i,dir,u)){
      if(prev.has(j)||!match(ctx,i,j)||Math.abs(H(g,j)-base)>flat||
         Math.abs(H(g,j)-H(g,u))>flat)continue
      prev.set(j,u)
      if(ahead>=.6-.0001)return chain(prev,j)
      queue.push(j)
    }
  }
  return null
}
export function outer(ctx,a,dir,sign){
  const {g}=ctx,queue=[a],prev=new Map([[a,a]]),reverseMm=new Map([[a,0]])
  for(let h=0;h<queue.length;h++){
    const i=queue[h],flatPath=apron(ctx,i,dir)
    if(flatPath)return {i,path:chain(prev,i),flat:flatPath}
    for(const {j,ahead} of forward(ctx,a,dir,i)){
      const back=reverseMm.get(i)+Math.max(0,(H(g,i)-H(g,j))*sign)
      if(prev.has(j)||!match(ctx,a,j)||ahead>1.8001||back>flat)continue
      prev.set(j,i);reverseMm.set(j,back);queue.push(j)
    }
  }
  return null
}

export function cause(g,label,s){
  const j=g.nearest(s.point,.34)
  if(j<0||j!==g.nearest(s.point))return 'unstable'
  if(label(j)!==s.floor||g.blockers.has(j)||g.manualRun?.[j])return 'wrongSurface'
  if(distance(g.xyz(j),s.point)>g.pitch*.75)return 'offset'
  if(Math.abs(g.xyz(j)[1]-s.point[1])>.2)return 'rise'
  return 'supported'
}
function endpoint(ctx,s){
  const {g}=ctx
  const i=g.nearest(s.point,.34)
  if(!open(ctx,i)||g.nearest(s.point)!==i||ctx.label(i)!==s.floor)return -1
  const p=g.xyz(i),dh=Math.abs(s.point[1]-p[1])
  if(dh>.285||Math.hypot(distance(p,s.point),1.2*dh)>.34)return -1
  return i
}

export function certify(environment,up,down){
  const {g}=environment
  const fail=reason=>({reason})
  if(!up||!down||[up,down].some(l=>!eligible(l)||l.kind!=='stairs'||
      l.provenance==='inferred'||l.from.paid!==l.to.paid||typeof l.from.paid!=='boolean')||
      up.physicalId!==down.physicalId||up.direction!=='up'||down.direction!=='down'||
      up.from.paid!==down.from.paid)return fail('unpaired')
  const ctx={...environment,paid:up.from.paid}
  const a=endpoint(ctx,up.from),b=endpoint(ctx,up.to)
  if(a<0||b<0||endpoint(ctx,down.from)!==b||endpoint(ctx,down.to)!==a||
     ![up,down].every(l=>l.declaredFloors?.length===2&&l.declaredFloors.includes(level(g,a))&&
       l.declaredFloors.includes(level(g,b))))return fail('anchor')
  const dir=axis(g.xyz(a),g.xyz(b))
  if(!dir||!up.from.axis||!down.from.axis||dot(dir,up.from.axis)<.98||
     dot(dir,down.from.axis)>-.98)return fail('axis')
  const path=spine(ctx,a,b,dir)
  if(!path)return fail('spine')
  const bottom=outer(ctx,a,dir.map(x=>-x),-1),top=outer(ctx,b,dir,1)
  if(!bottom||!top)return fail(!bottom?'bottom':'top')
  const stairs=adjacent(adjacent(reverse(bottom.path),path),top.path)
  const full=adjacent(adjacent(reverse(bottom.flat),stairs),top.flat)
  if(new Set(full).size!==full.length||
      !replay(g,actor(g,full[0],0,ctx.paid),full)||
      !replay(g,actor(g,full.at(-1),0,ctx.paid),reverse(full)))return fail('return')
  const ascent={stairs,entry:reverse(bottom.flat),exit:top.flat}
  const descent={stairs:reverse(stairs),entry:reverse(top.flat),exit:bottom.flat}
  return {reason:'certified',ascent,descent}
}

// Gate transition is the sole fare-changing event. A paid start uses the
// bank under examination, as in the baseline. Transfer lines stay forbidden.
export function complete(g,r,witness,corridor){
  const {before,gate}=r,{l,i,j}=gate
  const toGate=before?adjacent(adjacent(witness.entry,witness.stairs),corridor):[i]
  const fromGate=before?[j]:adjacent(adjacent(corridor,witness.stairs),witness.exit)
  if(!toGate||!fromGate||!gate.valid)return false
  const w=replay(g,actor(g,toGate[0],l.bankIndex,l.from.paid),toGate)
  if(!w||w.i!==i||fromGate[0]!==j||splitTransfer(g.data.transfer,w.point,g.xyz(j)))return false
  const v=vector(w.point,g.xyz(j))
  const hit=g.walk(w,...v,Math.hypot(...v))
  if(hit.i!==j||distance(hit.point,g.xyz(j))>.0001||hit.transferred||
     hit.paid!==(l.to.paid?l.bankIndex:-1))return false
  return !!replay(g,hit,fromGate)
}

// Preserve the previous outcome for every pre-existing success. Never adjust
// either endpoint using the destination, a chosen bank or a test trajectory.
export function restore(g,c){
  const covered=new Set(c.bridges.map(r=>r.item.l.physicalId))
  const candidates=c.outcomes.filter(r=>r.item.l.kind==='stairs'&&
    ['landing','height','disconnected','replay'].includes(r.reason)&&
    !covered.has(r.item.l.physicalId))
  const witnesses=new Map(),added=[],stats={}
  const inc=k=>stats[k]=(stats[k]??0)+1
  if(!candidates.length)return {witnesses,added,stats}
  const env=conditions(g,c)
  for(const id of new Set(candidates.map(r=>r.item.l.physicalId))){
    const flight=c.vertical.filter(x=>x.l.kind==='stairs'&&x.l.physicalId===id)
    const by=d=>flight.find(x=>x.l.direction===d)?.l
    const cert=certify(env,by('up'),by('down'))
    inc(cert.reason)
    if(cert.reason!=='certified')continue
    for(const q of flight)witnesses.set(q,q.l.direction==='up'?cert.ascent:cert.descent)
  }
  const todo=new Map()
  for(const r of candidates){
    const w=witnesses.get(r.item)
    if(!w)continue
    const u=r.before?w.stairs.at(-1):w.stairs[0]
    if(u===r.k||!r.gate.valid||u<0||r.k<0||env.zone(u)!==env.zone(r.k)||
      !match(env,u,r.k)){inc('side');continue}
    if(Math.abs(H(g,u)-H(g,r.k))>300){inc('height');continue}
    if(u===r.h&&r.reason==='disconnected'){inc('disconnected');continue}
    if(!todo.has(r.k))todo.set(r.k,[])
    todo.get(r.k).push({r,w,u})
  }
  const nextCell=new Int32Array(g.data.count),queue=new Int32Array(g.data.count)
  const keys=new Map(),cache=new Uint16Array(g.data.count)
  const label=i=>{
    if(!cache[i]){
      const code=JSON.stringify([g.floor(i),c.label(i)])
      if(!keys.has(code))keys.set(code,keys.size+1)
      cache[i]=keys.get(code)
    }
    return cache[i]
  }
  for(const [start,items] of todo){
    search(g,label,start,items.map(t=>t.u),nextCell,queue)
    for(const {r,w,u} of items){
      if(nextCell[u]===-1){inc('disconnected');continue}
      const path=[u]
      while(path.at(-1)!==start)path.push(nextCell[path.at(-1)])
      if(!r.before)path.reverse()
      if(!path.every(i=>env.zone(i)===r.item.l.from.paid&&!g.blockers.has(i))||
         !walk(g,label,path,r.gate.l.bankIndex,r.item.l.from.paid)||
         !walk(g,label,reverse(path),r.gate.l.bankIndex,r.item.l.from.paid)||
         !complete(g,r,w,path)){inc('replay');continue}
      const change={r,w,path}
      added.push(change)
    }
  }
  return {witnesses,added,stats}
}
