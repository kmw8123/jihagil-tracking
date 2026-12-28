import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {geometry,Probe} from './probe.mjs'
import {LiftInput,Stop,methods} from './input.mjs'

const doors={1:'openUp',[-1]:'openDown'}
function input(frame,i,d=0){
  const [seconds,motion,x,z,quiet,signed,source]=frame
  const bins=source.map((b,j)=>{
    const t=i*.5+.25*(j+1)
    const h=d*4*Math.max(0,Math.min(1,(t-1.5)/4))
    return [...b.slice(0,3),b[3]!==null?b[3]*Math.exp(-h/8434.5):null]
  })
  const pressure=bins.at(-1)?.[3]??bins[0]?.[3]??null
  return {ms:(i+1)*500,motion,delta:[x,z],axis:{quiet,signed},bins,pressure}
}

function replay(frames,stations){
  const signal=new LiftInput(),blind=new LiftInput()
  const gaps=methods.map(()=>new Stop()),probes=methods.map(()=>new Probe(stations))
  return frames.map((frame,i)=>{
    if(frame[0]!==.5*(i+1))throw Error('Bad clock')
    const obs=input(frame,i),empty=blind.step(obs,{}),result=signal.step(obs,doors)
    const {pressure,ms}=result.packets.walk
    const arms=methods.map((k,j)=>{
      const p=result.packets[k]
      if(ms!==p.ms||p.pressure!==pressure||empty.packets[k].delta.some((v,a)=>v!==obs.delta[a]))
        throw Error('Adapter changed time, pressure or disabled motion')
      return [...p.delta,...gaps[j].step(p),...probes[j].step(p)]
    })
    return [pressure,result.departure,result.brake,arms]
  })
}

function challenge(frames,d){
  let adapter,gaps
  return frames.map((frame,i)=>{
    if(i%16===0){
      adapter=new LiftInput()
      gaps=methods.map(()=>new Stop())
    }
    const {packets}=adapter.step(input(frame,i%16,d),doors)
    return methods.map((k,j)=>gaps[j].step(packets[k]))
  })
}

const stations=await geometry()
if(stations.length!==2)throw Error('Expected two registered maps')
const meta=stations.map(({key,origins,count,min,max})=>({key,origins:origins.length,
  count,minHeight:+min.toFixed(4),maxHeight:+max.toFixed(4)}))
const streams=JSON.parse(readFileSync(0,'utf8'))
const outputs=streams.map(frames=>{
  const evaluate=f=>[replay(f,stations),challenge(f,1),challenge(f,-1)]
  const all=evaluate(frames)
  const n=Math.floor(frames.length/2)
  assert.deepEqual(evaluate(frames.slice(0,n)),all.map(x=>x.slice(0,n)))
  return all
})
process.stdout.write(JSON.stringify({methods,meta,outputs}))
