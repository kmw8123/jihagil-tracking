import {Guarded} from './guarded.mjs'
import {Recovery} from './recovery.mjs'
import {distance,advance} from './surface.mjs'
import {signal} from './scenes.mjs'
const bank=l=>l.bankId??l.physicalId
const same=(a,b)=>a.kind===b.kind&&bank(a)===bank(b)&&a.from.floor===b.from.floor&&
 a.to.floor===b.to.floor&&a.from.paid===b.from.paid&&a.to.paid===b.to.paid
export function crossing(s,probe){
  if(s.negative){
    const index=s.category==='partial'?s.truth.findLastIndex(v=>v.category===s.link.kind):s.settled
    if(index<0)throw Error('No return')
    return {...s,links:[],crossed:[],settled:[index]}
  }
  let i=s.crossed
  if(s.link.kind==='gate'){
    const q=probe(s.origin,s.truth.map(z=>z.point))
    if(q?.hits?.length!==1||!q.hits[0].bankId||q.hits[0].bankId!==bank(s.link))return null
    i=q.hits[0].index
  }
  return {...s,links:[s.link],crossed:[i],settled:[i]}
}
export function inject(s,k,noise){
  const nominal=['clean','right','outage','long','short','left'].includes(k)
  let observations=signal(s,nominal?k:'clean')
  if(!nominal){
    const errors=k.startsWith('dev')?noise[+k[3]]:null
    let j=0,left=0,drift=0
    observations=observations.map(({ms,delta:[x,z]},i)=>{
      const p=s.truth[i]
      if(p.category==='elevator')x=z=0
      let a=1,b=0,h=p.h
      if(errors){
        const [c,d,e,n]=errors[j]
        a=c;b=d
        if(i>0){
          drift+=e/n
          if(++left>=n){left=0;j=(j+1)%errors.length}
        }
        h+=drift
      }
      if(k==='height')h*=1.12
      const absent=k==='shortGap'&&i%16>=12
      return {ms,delta:[a*x-b*z,b*x+a*z],pressure:absent?null:1000*Math.exp(-h/8434.5)}
    })
  }
  if(k==='moving'){
    const i=s.crossed.at(-1)
    if(s.truth[i+6]?.category!=='flat')return null
    const keep=(v,n)=>n<=i||n>i+5
    return {s:{...s,truth:s.truth.filter(keep)},observations:observations.filter(keep).map((v,i)=>({...v,ms:i*500}))}
  }
  return {s,observations}
}
export function scoreCase(map,prior,probe,s,observations){
  const heights=new Map()
  for(const l of map.links)for(const q of [l.from,l.to]){
    if(!q.floor)continue
    const a=heights.get(q.floor)??[];a.push(q.point[1]);heights.set(q.floor,a)
  }
  const levels=[...heights].map(([f,a])=>[f,a.sort((a,b)=>a-b)[Math.floor(a.length/2)]])
  const methods={guard:new Guarded(map,s.origin,prior,probe),recovery:new Recovery(map,s.origin,prior,probe)}
  const paths={raw:[],guard:[],recovery:[]}
  let p=s.origin.point.slice(),floor=s.origin.floor
  for(const input of observations){
    p=advance(p,input.delta)
    if(input.pressure){
      const y=s.origin.point[1]-8434.5*Math.log(input.pressure/observations[0].pressure)
      floor=levels.reduce((a,b)=>Math.abs(a[1]-y)<=Math.abs(b[1]-y)?a:b)[0]
    }
    paths.raw.push({point:p,floor})
    for(const [k,m] of Object.entries(methods))paths[k].push(m.step(input))
  }
  const summary={}
  const after=s.settled.at(-1)
  for(const [k,track] of Object.entries(paths)){
    const events=track.flatMap((v,i)=>v.event?[{i,l:v.event}]:[])
    const seen=new Set()
    let wrong=0,early=0
    for(const {l,i} of events){
      const j=s.links.findIndex(r=>same(r,l))
      if(j<0||seen.has(j)){wrong++;continue}
      if(i<s.crossed[j]){early++;continue}
      if(i>=(s.crossed[j+1]??Infinity)){wrong++;continue}
      seen.add(j)
    }
    const correct=seen.size===s.links.length&&wrong+early===0
    const m=summary[k]={cases:1,ok:+correct,wrong:+(wrong+early>0),early:+!!early,
      missing:s.links.length-seen.size,first:+seen.has(0),second:+seen.has(1),events:events.length,
      rejoinError:+track.some((p,i)=>p.rejoin&&(s.category!=='partial'||!same(p.rejoin,s.link)||i<after)),
      rejoined:+track.some(p=>p.rejoin),fixed:0,lost:0,points:0,hit3:0,hit5:0,floor:0,pending:0,
      end3:0,end5:0,endFloor:0,endPending:0,endPaid:0,endJoint:0,recovered:0}
    let missed=false
    for(let i=after;i<track.length;i++){
      const truth=s.truth[i],v=track[i],b=paths.raw[i]
      const d=distance(v.point,truth.point)
      const right=!v.pending&&v.floor===truth.floor
      const good=right&&d<=5
      const base=b.floor===truth.floor&&distance(b.point,truth.point)<=5
      m.points++;m.hit3+=+(right&&d<=3);m.hit5+=+good;m.floor+=+right;m.pending+=+!!v.pending
      m.fixed+=+(!base&&good);m.lost+=+(base&&!good)
      if(!good)missed=true
      else if(missed)m.recovered=1
      if(i===track.length-1){
        m.end3=+(right&&d<=3);m.end5=+good;m.endFloor=+right;m.endPending=+!!v.pending
        m.endPaid=+(v.paid===(s.links.at(-1)?.to.paid??s.origin.paid))
        m.endJoint=+(good&&correct&&m.endPaid===1&&!m.rejoinError)
      }
    }
    if(k==='raw')for(const key of ['ok','wrong','early','first','second','missing','events','endPaid','endJoint','rejoinError','rejoined'])delete m[key]
  }
  return summary
}
