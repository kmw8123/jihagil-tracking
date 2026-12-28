import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {record} from '../corridor_graph/measure.mjs'
import {stream} from '../corridor_graph/model.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {vector,distance,dot,turn,norm} from '../surface.mjs'
import {withStairs} from './measure.mjs'

// Only the offline generator sees the original walk. It must test every
// modified segment using the actual collision and fare API.
export function safe(a,path,probe){
  const q=probe(a,path)
  return !!q&&q.paid===a.paid&&!q.crossings&&distance(q.point,path.at(-1))<.001
}
function legal(a,b){
  return a&&b&&a.floor===b.floor&&a.paid===b.paid&&distance(a.point,b.point)>.05
}
export function parallel(row,sign){
  const truth=row.truth.slice(),observations=row.observations.slice()
  let changed=0,blocks=0,held=0
  for(let j=1;j<truth.length;){
    const a=truth[j-1]
    if(!legal(a,truth[j])){j++;continue}
    const d=vector(a.point,truth[j].point),u=d.map(x=>x/norm(d))
    let k=j
    while(k+1<truth.length&&legal(truth[k],truth[k+1])){
      const v=vector(truth[k].point,truth[k+1].point)
      if(Math.abs(turn(v,u))>1e-6||dot(v,u)<0)break
      k++
    }
    const l=distance(a.point,truth[k].point)
    if(l>=10&&k-j>=8){
      const candidate=[]
      for(let i=j;i<=k;i++){
        const p=truth[i].point,x=distance(a.point,p)
        const off=sign*Math.min(1.25,.30*x,.30*(l-x))
        candidate.push([p[0]-u[1]*off,p[1],p[2]+u[0]*off])
      }
      if(safe(a,candidate,row.probe)){
        for(let i=j;i<=k;i++){
          const p=candidate[i-j]
          if(distance(p,truth[i].point)>.50)changed++
          truth[i]={...truth[i],point:p}
          observations[i]={...observations[i],delta:vector(truth[i-1].point,p)}
        }
        blocks++
      }else held++
    }
    j=k+1
  }
  return {...row,truth,observations,changed,blocks,held}
}

export function avoid(row,kind){
  const index=row.events.find(q=>q.kind==='gate')
  const {truth,probe,observations}=row
  const g=row.map.links.find(l=>l.kind==='gate'&&!l.from.paid&&l.bankIndex===index.bankIndex)
  const axis=g.from.axis,point=g.center
  let j=index.sample-1
  if(kind==='parallel')while(j>1&&truth[j]&&Math.abs(dot(vector(point,truth[j].point),axis))<1.3)j--
  const a=truth[j]
  if(!a||a.paid||a.floor!==g.from.floor)return
  const route=[]
  if(kind==='back'){
    for(let i=j-1;i>=Math.max(0,j-9);i--){
      const b=truth[i]
      if(!b||b.floor!==a.floor||b.paid)break
      route.push(b.point)
    }
    if(route.length<4||!safe(a,route,probe))return
  }else if(kind==='parallel'){
    for(const sign of [1,-1]){
      const steps=[1,2,3,4].map(k=>[a.point[0]+axis[1]*k*sign*.5,a.point[1],a.point[2]-axis[0]*k*sign*.5])
      if(safe(a,steps,probe)){route.push(...steps);break}
    }
    if(!route.length)return
  }
  const data=observations.slice(0,j+1)
  let p=a.point
  for(const t of route.concat(Array(10).fill(route.at(-1)??p))){
    data.push({ms:data.length*500,pressure:observations[j].pressure,delta:vector(p,t)})
    p=t
  }
  return {data,expected:{...a,point:p},n:j+1}
}

export function reject(q,path){
  const last=path.at(-1)
  return {falseGate:+path.some(r=>r.event?.kind==='gate'),
    paid:+path.some(r=>!r.pending&&r.paid),
    missing:+last.pending,deadEnd:+(!last.pending&&last.paid),
    end5:+(!last.pending&&!last.paid&&last.floor===q.expected.floor&&distance(last.point,q.expected.point)<=5)}
}
export async function replay(make=withStairs,log=()=>{},options={}){
  const {offset=4,prefix=52001}=options
  const seen={},scores=[],negative=[]
  await visitCore(row=>{
    const {map,graph,origin,mode,observations}=row
    const key=map.key+'_'+mode
    const hash=JSON.stringify([origin,observations]),set=seen[key]??=new Set()
    if(set.has(hash))return
    const seq=set.size
    set.add(hash)
    if(seq<offset)return
    const base=prefix+(mode==='stairs'?0:500)+(map.key==='wangsimni'?1000:0)+seq*2
    for(const sign of [1,-1]){
      const test=parallel(row,sign)
      const seed=base+ +(sign===1)
      const noisy=perturb(test.observations,seed)
      const {q}=record(test,noisy,make,null,seed)
      scores.push({key,seq,seed,changed:test.changed,blocks:test.blocks,held:test.held,q})
    }
    const input={origin,graph,prior}
    for(const seed of [0,base]){
      const ref=stream(input,seed?perturb(observations,seed):observations,make).path
      for(const kind of ['stop','back','parallel']){
        const test=avoid(row,kind)
        if(!test){negative.push({key,seq,seed,kind,unsupported:true});continue}
        const {path,firstLost}=stream(input,seed?perturb(test.data,seed):test.data,make)
        assert.deepEqual(path.slice(0,test.n),ref.slice(0,test.n))
        negative.push({key,seq,seed,kind,dead:+(firstLost>=0),...reject(test,path)})
      }
    }
    log(key,seq,scores.at(-1).q.hit5,scores.at(-1).q.all)
  },{limit:offset+4,compileStation:fullMap,allow:k=>k!=='gangnam'})
  return {synthetic:true,fieldVerified:false,reports:scores,negative}
}
if(process.argv.includes('--off-center')){
  const r=await replay(withStairs,console.log)
  writeFileSync(new URL('offset.json',import.meta.url),JSON.stringify(r,null,2)+'\n',{flag:'wx'})
}
