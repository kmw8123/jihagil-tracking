// Local grid coordinates stay in memory. No endpoint is invented for a missing cell.
import {distance,dot,vector} from '../surface.mjs'
import {strictPC} from '../strict_probe.mjs'

const height=(g,i)=>g.cells[4*i+2]
const xyz=(g,i)=>g.xyz(i)
export function supported(g,label,side){
  if(typeof side.paid!=='boolean'||!side.floor)return -1
  const i=g.nearest(side.point,.34)
  if(i<0||g.manualRun?.[i]||g.blockers.has(i)||label(i)!==side.floor)return -1
  const q=xyz(g,i)
  return distance(q,side.point)<=g.pitch*.75&&Math.abs(q[1]-side.point[1])<=.2?i:-1
}
export function admissible(g,i,d){
  const k=4*i+d,j=g.links[k]
  if(j<0)return -1
  const q=4*j+(d^1)
  if(g.links[q]!==i||g.fare[k]||g.fare[q]||g.wrongWay?.[k]||g.wrongWay?.[q]||
    g.manualRun?.[i]||g.manualRun?.[j]||Math.abs(height(g,i)-height(g,j))>65)return -1
  return j
}
// The transfer permission depends on the bank of entry. Exclude the
// transfer line itself regardless of which bank would authorize passage.
export function splitTransfer(t,a,b){
  if(!t)return false
  if(Math.min(a[1],b[1])>t.lane[1]+.4||Math.max(a[1],b[1])<t.lane[1]-.4)return false
  const signed=p=>dot(vector(t.lane,p),t.normal)
  const f=signed(a),g=signed(b)
  if(f*g>0)return false
  const side=p=>dot(vector(t.lane,p),[t.normal[1],-t.normal[0]])
  const lo=Math.min(side(t.a),side(t.b),0),hi=Math.max(side(t.a),side(t.b),0)
  return Math.max(side(a),side(b))>=lo-.03&&Math.min(side(a),side(b))<=hi+.03
}

export function search(g,label,start,targets,next,queue){
  next.fill(-1)
  next[start]=start;queue[0]=start
  const todo=new Set(targets)
  todo.delete(start)
  const level=label(start),base=height(g,start)
  let size=1
  for(let head=0;head<size&&todo.size;head++){
    const i=queue[head]
    for(let d=0;d<4;d++){
      const j=admissible(g,i,d)
      if(j<0||next[j]!==-1||Math.abs(height(g,j)-base)>300||label(j)!==level)continue
      if(g.data.transfer&&splitTransfer(g.data.transfer,g.xyz(i),g.xyz(j)))continue
      next[j]=i;queue[size++]=j
      todo.delete(j)
    }
  }
  return next
}
export function walk(g,label,path,bank,paid){
  if(!path.length)return false
  const start=path[0],level=label(start),base=height(g,start)
  const initial={point:g.xyz(start),i:start,paid:paid?bank:-1,arrived:false}
  let w=initial
  for(let k=1;k<path.length;k++){
    const j=path[k],p=g.xyz(j),v=vector(w.point,p)
    if(splitTransfer(g.data.transfer,w.point,p))return false
    w=g.walk(w,...v,Math.hypot(...v))
    if(w.i!==j||w.paid!==initial.paid||w.transferred||distance(w.point,p)>.001||
        label(j)!==level||Math.abs(height(g,j)-base)>300)return false
  }
  return true
}

function crossing(g,probe,gate,i,j){
  if(i<0||j<0||i===j)return false
  const start={...gate.from,point:g.xyz(i)},goal=g.xyz(j)
  const hit=probe(start,[goal])
  if(!hit||hit.hits.length!==1||hit.hits[0].bankId!==gate.bankId||
     hit.paid!==gate.to.paid||distance(hit.point,goal)>.001)return false
  const w={point:start.point,i,paid:start.paid?gate.bankIndex:-1,arrived:false}
  const v=vector(w.point,goal)
  const x=g.walk(w,...v,Math.hypot(...v))
  return x.i===j&&!x.transferred&&x.paid===(gate.to.paid?gate.bankIndex:-1)
}

function straight(g,label,path,bank,paid){
  const i=path[0],j=path.at(-1),a=g.xyz(i),b=g.xyz(j)
  const count=Math.ceil(distance(a,b)/(.45*g.pitch))
  let w={point:a,i,paid:paid?bank:-1,arrived:false}
  const level=label(i),base=height(g,i)
  for(let k=1;k<=count;k++){
    const p=a.map((x,z)=>x+k*(b[z]-x)/count)
    const v=vector(w.point,p)
    const x=g.walk(w,...v,Math.hypot(...v))
    if(x.transferred||x.paid!==w.paid||distance(x.point,p)>.001||
      Math.abs(height(g,x.i)-base)>300||label(x.i)!==level||
      splitTransfer(g.data.transfer,w.point,x.point))return false
    if(x.i!==w.i){
      const dx=g.cells[4*x.i]-g.cells[4*w.i],dz=g.cells[4*x.i+1]-g.cells[4*w.i+1]
      const h=dx>0?0:1,t=dz>0?2:3
      if(dx&&dz){
        const l=admissible(g,w.i,h),m=admissible(g,w.i,t)
        if(l<0||m<0||admissible(g,l,t)!==x.i||admissible(g,m,h)!==x.i||
          label(m)!==level||label(l)!==level||
          Math.abs(height(g,l)-base)>300||Math.abs(height(g,m)-base)>300)return false
      }else if(admissible(g,w.i,dx?h:t)!==x.i)return false
    }
    w=x
  }
  return w.i===j
}

export const eligible=l=>l.eligible===true&&l.directionKnown===true&&!l.observationOnly&&!l.simulationOnly&&
  l.provenance!=='inferred'&&l.routeEligible===false&&l.operationVerified===false&&
  l.fieldVerified===false&&l.directionId!=null&&
  (l.kind==='gate'?l.crossingProbe===true:l.kind==='elevator'||l.straightProbe===true)

// Each gate makes two independent searches, one on each side. Build
// paths before looking at any test case, never from a selected journey.
export function compile(app,g,row){
  if(!row.pinned||!row.scene||row.station!==g.data.station)throw Error('Map version mismatch')
  const probe=strictPC(app,g,row)
  const labels=new Uint16Array(g.data.count),levels=new Map()
  const label=i=>app.stationFloorLabel(row.station,g.floor(i),height(g,i)/1000,g.cells[4*i+1]*g.pitch)
  const code=i=>{
    if(!labels[i]){
      const str=label(i)
      if(!levels.has(str))levels.set(str,levels.size+1)
      labels[i]=levels.get(str)
    }
    return labels[i]
  }
  const links=row.links.filter(eligible).map(l=>({l,i:supported(g,label,l.from),j:supported(g,label,l.to)}))
  const gates=links.filter(q=>q.l.kind==='gate')
  const vertical=links.filter(q=>q.l.kind!=='gate')
  const next=new Int32Array(g.data.count),queue=new Int32Array(g.data.count)
  const bridges=[],outcomes=[]
  for(const gate of gates){
    const {l,i,j}=gate
    gate.valid=crossing(g,probe,l,i,j)
    for(const before of [true,false]){
      const x=before?l.from:l.to,k=before?i:j
      const trials=[]
      for(const item of vertical){
        const y=before?item.l.to:item.l.from,h=before?item.j:item.i
        const r={gate,item,before,k,h,reason:null}
        if(x.paid!==y.paid)r.reason='fare'
        else if(x.floor!==y.floor)r.reason='level'
        else if(!gate.valid)r.reason='gate'
        else if(item.i<0||item.j<0||item.i===item.j)r.reason='landing'
        else if(h===k)r.reason='coincident'
        else if(Math.abs(height(g,h)-height(g,k))>300)r.reason='height'
        else trials.push(r)
        outcomes.push(r)
      }
      if(!trials.length)continue
      search(g,code,k,trials.map(r=>r.h),next,queue)
      for(const r of trials){
        if(next[r.h]===-1){r.reason='disconnected';continue}
        const path=[r.h]
        while(path.at(-1)!==k)path.push(next[path.at(-1)])
        if(!before)path.reverse()
        if(!walk(g,code,path,l.bankIndex,x.paid)){r.reason='replay';continue}
        r.reason=straight(g,code,path,l.bankIndex,x.paid)?'straight':'around'
        r.path=path
        bridges.push(r)
      }
    }
  }
  return {gates,vertical,bridges,outcomes,label}
}
