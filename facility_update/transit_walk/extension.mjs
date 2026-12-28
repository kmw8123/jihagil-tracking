import {axis} from '../maps/shared.mjs'
import {vector,distance,dot,turn,signedLevel} from '../surface.mjs'
import {next,outer,replay} from '../transit_contact/contact.mjs'

const mm=(g,i)=>g.cells[4*i+2]
const same=(x,y)=>x.length===y.length&&x.every((a,i)=>a===y[i])
const expected=['height-or-floor-unresolved','model-floor-conflict','same-floor']
export function candidate(l){
  return l.kind==='stairs'&&l.eligible===false&&l.directionKnown===true&&l.straightProbe===true&&
    l.routeEligible===false&&l.operationVerified===false&&l.fieldVerified===false&&
    !l.simulationOnly&&!l.observationOnly&&l.provenance!=='inferred'&&l.directionId!=null&&
    typeof l.from.paid==='boolean'&&l.from.paid===l.to.paid&&l.from.floor===l.to.floor&&
    l.declaredFloors?.length===2&&l.declaredFloors[0]!==l.declaredFloors[1]&&
    same(l.why.split('|').sort(),expected)
}
function straight(ctx,origin,dir,j){
  const v=vector(ctx.g.xyz(origin),ctx.g.xyz(j))
  return {width:Math.abs(turn(v,dir)),ahead:dot(v,dir)}
}
// The app's last tread can be stored in the upper mesh. Do not relabel
// that cell. Follow consecutive edges until a real lower floor appears.
function trace(ctx,a,dir,can,cap,goal){
  const {g}=ctx,q=[a],parent=new Map([[a,a]])
  for(let k=0;k<q.length;k++){
    const i=q[k],pos=straight(ctx,a,dir,i)
    for(let d=0;d<4;d++){
      const j=g.links[4*i+d]
      if(j<0||parent.has(j))continue
      const p=straight(ctx,a,dir,j)
      if(p.ahead<=pos.ahead+1e-6||p.ahead>cap+1e-6||p.width>g.pitch+1e-6||
        !can(i,j)||next(ctx,i,d)!==j)continue
      parent.set(j,i)
      if(goal(j)){
        const path=[j]
        while(path.at(-1)!==a)path.push(parent.get(path.at(-1)))
        return path.reverse()
      }
      q.push(j)
    }
  }
  return null
}

export function extend(base,up,down){
  if(!up||!down||!candidate(up)||!candidate(down)||up.direction!=='up'||down.direction!=='down'||
      up.physicalId!==down.physicalId||!same(up.declaredFloors,down.declaredFloors)||
      up.from.paid!==down.from.paid)return null
  const {g}=base
  const [lower,upper]=up.declaredFloors.slice().sort((a,b)=>signedLevel(a)-signedLevel(b))
  if(signedLevel(upper)-signedLevel(lower)!==1)return null
  const ctx={...base,paid:up.from.paid}
  const anchor=s=>{
    const v=g.nearest(s.point,.34)
    return v>=0&&v===g.nearest(s.point)&&g.floor(v)===upper&&ctx.label(v)===upper&&s.floor===upper?v:-1
  }
  const a=anchor(up.from),b=anchor(up.to)
  if(a<0||b<0||a!==anchor(down.to)||b!==anchor(down.from)||mm(g,b)-mm(g,a)<1500)return null
  const dir=axis(g.xyz(a),g.xyz(b))
  if(!dir||!up.from.axis||!down.from.axis||dot(dir,up.from.axis)<.98||dot(dir,down.from.axis)>-.98)return null
  const rev=dir.map(v=>-v)
  const above=j=>g.floor(j)===upper&&ctx.label(j)===upper
  const below=j=>g.floor(j)===lower&&ctx.label(j)===lower
  const core=trace(ctx,a,dir,(i,j)=>above(j)&&mm(g,j)>=mm(g,i),
    distance(g.xyz(a),g.xyz(b)),j=>j===b)
  if(!core)return null
  const top=outer(ctx,b,dir,1)
  if(!top)return null
  let low
  const toe=trace(ctx,a,rev,(i,j)=>mm(g,j)<=mm(g,i)&&(below(j)||above(i)&&above(j)),.6,j=>{
    if(!below(j)||mm(g,a)-mm(g,j)<65)return false
    low=outer(ctx,j,rev,-1)
    return !!low&&low.i===j
  })
  if(!toe||!low)return null
  const path=[...toe.slice().reverse(),...core.slice(1),...top.path.slice(1)]
  const all=[...low.flat.slice().reverse(),...path.slice(1),...top.flat.slice(1)]
  const start=i=>({i,point:g.xyz(i),paid:ctx.paid?0:-1,arrived:false})
  if(new Set(all).size!==all.length||!replay(g,start(all[0]),all)||
     !replay(g,start(all.at(-1)),all.slice().reverse()))return null
  return {path}
}

export function supplemental(ctx,row){
  const groups=new Map(),held=new Set()
  const graph={from:new Map(ctx.expanded.from),to:new Map(ctx.expanded.to),size:ctx.expanded.size}
  const assign=(map,k,x)=>map.set(k,[...map.get(k)??[],x])
  let passed=0
  for(const l of row.links.filter(candidate)){
    if(!groups.has(l.physicalId))groups.set(l.physicalId,[])
    groups.get(l.physicalId).push(l)
  }
  for(const group of groups.values()){
    const up=group.find(l=>l.direction==='up'),down=group.find(l=>l.direction==='down')
    const witness=group.length===2&&extend(ctx,up,down)
    if(!witness){held.add(group);continue}
    passed++
    for(const l of [up,down]){
      const path=l===up?witness.path:witness.path.slice().reverse()
      const arc={l,path,conditional:true}
      assign(graph.from,path[0],arc)
      assign(graph.to,path.at(-1),arc)
      graph.size++
    }
  }
  return {graph,passed,held:held.size}
}
