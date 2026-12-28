import {turn} from '../corridor_turn/model.mjs'
import {support,choose} from '../lift_reserve/model.mjs'
import {norm} from '../surface.mjs'
const vector=a=>a.reduce((v,d)=>[v[0]+d[0],v[1]+d[1]],[0,0])
const valid=({pressure,delta})=>delta?.length===2&&delta.every(Number.isFinite)&&norm(delta)<=1.500001&&
  Number.isFinite(pressure)&&pressure>=250&&pressure<=1150

export function previous(graph,history){
  const result=[]
  for(let k=1;k<=history.length;k++){
    const tail=history.slice(-k),{beam,h}=tail[0]
    if(!beam.length)continue
    const v=tail.map(t=>t.delta),s=v.reduce((n,d)=>n+norm(d),0)
    const heading=vector(v)
    if(norm(heading)<.9*s)continue
    const group=support(graph,beam,heading,false,h)
    group.list=group.list.filter(a=>Math.abs(a.d-s)<=1.5)
    if(group.list.length)result.push({...group,k})
  }
  return result
}
export function restore(stop,delta,graph){
  const now=choose(stop,stop.heights,delta,graph)
  if(now)return {...now,k:0}
  const options=new Map()
  for(const old of stop.old){
    const q=choose(old,stop.heights,delta,graph)
    if(!q)continue
    const key=JSON.stringify([q.e.link.directionId,q.p.key])
    if(!options.has(key))options.set(key,{...q,k:old.k})
  }
  if(options.size!==1)return
  const pick=[...options.values()][0]
  for(const item of [stop,...stop.old]){
    for(const a of item.list){
      if(Math.abs(a.e.b.point[1]-stop.heights.at(-1))>.4)continue
      if(a.e.link.directionId!==pick.e.link.directionId||a.p.key!==pick.p.key)return
    }
  }
  return pick
}
const config={
  turn:{plain:true},forward:{},both:{over:true},early:{look:true},extended:{over:true,look:true}
}
function branch(t,found,h){
  const {p,e}=found
  const landing={...p,node:e.b,arc:null,point:e.b.point,floor:e.b.floor,s:0,
    lift:null,angle:0,cost:0,arrival:e.link}
  return Object.assign(Object.create(Object.getPrototypeOf(t)),t,{beam:[landing],h:h.slice(-4)})
}

function prepare(c,x){
  if(c.opt.plain)return
  const {ms,delta,pressure}=x
  const t=c.t
  if(!valid(x)){
    c.recent=[];c.past=[];c.stop=null
    return
  }
  if(norm(delta)<1e-8){
    if(!c.stop&&c.recent.length&&(t.beam.length||c.opt.look)){
      const g=support(t.graph,t.beam,vector(c.recent),c.opt.over,t.h.at(-1))
      c.stop={...g,old:c.opt.look?previous(t.graph,c.past):[],heights:[]}
    }
    if(c.stop){
      if(c.stop.heights.length>=120){c.stop=null;c.recent=[];c.past=[]}
      else c.stop.heights.push(t.height-8434.5*Math.log(pressure/t.ref))
    }
    return
  }
  if(c.stop){
    if(!t.beam.length){
      const found=restore(c.stop,delta,t.graph)
      if(found){
        const {sign,d,k,e}=found
        c.t=branch(t,found,c.stop.heights)
        c.attempts.push({ms,sign,d,k,id:e.link.directionId})
      }
    }
    c.recent=[];c.stop=null;c.past=[]
  }
  c.recent.push(delta.slice())
  if(c.recent.length>3)c.recent.shift()
  if(c.opt.look){
    c.past.push({beam:c.t.beam,h:c.t.h.at(-1),delta:delta.slice()})
    if(c.past.length>4)c.past.shift()
  }
}

// Identical tracker objects receive a given input once. A new hypothesis
// has its own tracker from the first tick that differs, before stepping.
export function simultaneous(input,names=Object.keys(config)){
  const t=turn(input)
  const cases=names.map(name=>({t,name,opt:config[name],past:[],recent:[],stop:null,attempts:[]}))
  return {cases,step({ms,delta,pressure}){
    const x={ms,delta,pressure}
    for(const c of cases)prepare(c,x)
    const responses=new Map()
    for(const c of cases){
      if(!responses.has(c.t))responses.set(c.t,c.t.step(x))
      const answer=responses.get(c.t)
      if(answer.event){
        c.past=[]
        if(norm(delta)<1e-8){c.stop=null;c.recent=[]}
      }
    }
    return cases.map(c=>responses.get(c.t))
  }}
}
export function history(input,name='extended'){
  const f=simultaneous(input,[name]),c=f.cases[0]
  return {step:x=>f.step(x)[0],get beam(){return c.t.beam},attempts:c.attempts}
}
