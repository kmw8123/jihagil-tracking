// Optional 500ms spatial observation. Never feed a provisional fix into
// the next sample, nor confirm an equipment identity from the position alone.
import {PauseAware} from '../consensus/pause.mjs'
import {validateExit} from '../consensus/landing.mjs'
import {advance,distance,vector,norm,dot,turn} from '../surface.mjs'
const bank=l=>l.bankId??l.physicalId
const add=(a,b)=>[a[0]+b[0],a[1]+b[1]]
const extent=a=>a.reduce((s,v)=>s+norm(v),0)
const sum=a=>a.reduce(add,[0,0])
const bounded=v=>Number.isFinite(v)&&v>250&&v<1150
const angle=(a,b)=>Math.atan2(turn(a,b),dot(a,b))
const spread=a=>Math.max(...a)-Math.min(...a)

export function change(rows){
  const n=rows.length
  if(n<8||n>150||rows.some(q=>!bounded(q.pressure)))return null
  const p=rows[n-1].pressure
  const h=rows.map(q=>-8434.5*Math.log(q.pressure/p))
  const dir=-Math.sign(h[0])
  if(Math.abs(h[0])<1.5||Math.abs(h[n-2])>.045)return null
  let b=n-2
  while(b>0&&Math.abs(h[b-1])<=.18&&Math.abs(h[b-1]-h[b])<=.045)b--
  if(b<6||dir*(h[b]-h[b-1])<.055)return null
  let a=b
  while(a>0&&dir*(h[a]-h[a-1])>.045){
    if(Math.abs(h[a]-h[a-1])>1.25)return null
    a--
  }
  const dh=h[b]-h[a]
  if(a<2||b-a<4||Math.abs(dh)<1.5||spread(h.slice(0,a+1))>.7)return null
  const d=rows.map(q=>q.delta)
  return {head:d.slice(0,a+1),mid:d.slice(a+1,b+1),tail:d.slice(b+1),dh}
}

function candidate(q,l,ref,prior){
  if(l.kind==='gate'||l.from.floor!==ref.floor||l.to.floor===ref.floor)return null
  const rise=l.to.point[1]-l.from.point[1]
  if(rise*q.dh<=0||Math.abs(rise-q.dh)>Math.min(.55,Math.abs(rise)*.1))return null
  const walking=extent(q.mid)>2, chord=vector(l.from.point,l.to.point)
  if(!walking&&(l.kind==='stairs'||(extent(q.tail)<.25&&q.tail.length<4)))return null
  if(walking&&(l.kind==='elevator'||norm(chord)<1.0))return null
  const expected=vector(ref.point,l.from.point),measured=sum(q.head),length=extent(q.head)
  const residual=expected.map((x,i)=>x-measured[i])
  const variance=(.3+Math.hypot(prior.angle_rad,prior.speed_log)*Math.max(norm(measured),.35*length))
  let cost=(norm(residual)/variance)**2+((rise-q.dh)/.3)**2
  if(norm(residual)>.2+.35*length||!Number.isFinite(cost)||cost>8)return null
  if(walking){
    const actual=sum(q.mid)
    if(norm(actual)<1||norm(actual)<.8*extent(q.mid)||dot(actual,chord)<=0)return null
    cost+=(angle(actual,chord)/prior.angle_rad)**2+(Math.log(norm(actual)/norm(chord))/prior.speed_log)**2
    if(!Number.isFinite(cost)||cost>8)return null
  }
  let point=ref.point
  const path=[]
  for(const v of q.head){
    if(norm(v)===0)continue
    const f=norm(v)/length
    const w=add(v,residual.map(x=>x*f))
    if(dot(v,w)<=0||norm(w)>1.5)return null
    point=advance(point,w)
    path.push(point)
  }
  if(!path.length||distance(point,l.from.point)>.001)path.push(l.from.point.slice())
  return {path,cost}
}

function approach(probe,map,ref,path,l,gates){
  const p=probe(ref,path)
  if(!p||p.paid!==l.from.paid||distance(p.point,l.from.point)>.06||
      Math.abs(p.point[1]-l.from.point[1])>.3||p.points.length!==path.length||
      p.points.some((v,i)=>distance(v,path[i])>.06||Math.abs(v[1]-ref.point[1])>.32))return false
  if(!p.crossings)return !gates.length&&ref.paid===p.paid
  if(p.crossings!==1||p.hits?.length!==1||gates.length>1)return false
  const h=p.hits[0]
  return !!h?.bankId&&Number.isInteger(h.index)&&h.index>=0&&h.index<path.length&&
    (!gates.length||bank(gates[0])===h.bankId)&&map.links.some(g=>g.kind==='gate'&&
       g.eligible&&bank(g)===h.bankId&&g.from.floor===ref.floor&&g.to.floor===ref.floor&&
       g.from.paid===ref.paid&&g.to.paid===p.paid)
}

export function position(map,ref,prior,probe,rows,gates){
  const q=change(rows)
  if(!q)return null
  let minMissing=Infinity
  const choices=[]
  for(const l of map.links){
    const fit=candidate(q,l,ref,prior)
    if(!fit)continue
    if(!l.eligible||!l.directionKnown||l.simulationOnly||l.provenance==='inferred'){
      minMissing=Math.min(minMissing,fit.cost)
      continue
    }
    if(!approach(probe,map,ref,fit.path,l,gates))continue
    const result=validateExit(probe,l,q.tail)
    if(result)choices.push({result,cost:fit.cost})
  }
  if(!choices.length)return null
  const best=choices.sort((a,b)=>a.cost-b.cost)[0]
  if(best.cost+3>=minMissing)return null
  const r=best.result
  if(choices.some(x=>x.cost<=best.cost+4.6&&(x.result.paid!==r.paid||
      x.result.floor!==r.floor||distance(x.result.point,r.point)>2.5)))return null
  return r
}
export class Early extends PauseAware{
  step(sample){
    const s=super.step(sample)
    if(!s.pending||s.event||this.expired)return s
    const q=position(this.inventory,this.ref,this.prior,this.probe,this.buffer,this.gates)
    if(!q)return s
    return {...s,...q,event:null,weight:null,correction:distance(s.point,q.point),pending:false,earlyFix:true}
  }
}
