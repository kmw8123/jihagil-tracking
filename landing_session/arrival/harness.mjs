import {Confirmation} from './confirm.mjs'
import {LastArrival} from './late.mjs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync,writeFileSync} from 'node:fs'
import {resolve,join} from 'node:path'
import {reference} from '../velocity/station.mjs'
import {ContextMotion} from '../velocity/context.mjs'
import {load} from '../../mobile_links/load.mjs'
import {gangnamConfig,interchangeConfig} from '../config.mjs'
import {decorate} from '../walk.mjs'
import {decorate as arrival} from './session.mjs'
import {Axis} from '../../app_stream/axis.mjs'
import {levelCode} from '../../station_system/tracking.mjs'
import {Bridge,planarUnit} from '../../app_stream/receiver.mjs'
import {TimeModel} from '../../temporal_live/live.mjs'
import {decode} from '../../stride_bridge/live.mjs'
import {loadVertical} from '../../vertical_feed/live.mjs'

const at=f=>new URL(f,import.meta.url)
const digest=b=>createHash('sha256').update(b).digest('hex')
const read=f=>JSON.parse(readFileSync(at(f),'utf8'))
export const old=reference(),prior=read('../velocity/guarded.json')
const app=resolve(process.argv[2]),root=join(process.env.JIHAGIL_DATA,'vertical_modes')
const check=f=>digest(readFileSync(at(f),'utf8').replaceAll('\r\n','\n'))
function verify(){
  for(const [file,hash] of Object.entries(read('../../mobile_links/report.json').source.app))
    assert.equal(digest(readFileSync(join(app,file))),hash,file)
  for(const [file,hash] of Object.entries(prior.source))
    assert.equal(check('../velocity/'+file),hash,file)
}
verify()
const weights={pace:readFileSync(process.argv[3])}
for(const [k,file] of Object.entries({walk:'landing-walk-4s-v1.json',slope:'landing-slope-v1.json',
    causal:'lift-causal-v1.bin',pressure:'lift-pressure-v1.bin'}))weights[k]=readFileSync(join(root,file))
for(const [k,b] of Object.entries(weights))assert.equal(digest(b),prior.models[k])
const pace=decode(weights.pace),locomotion=JSON.parse(weights.walk),coef=JSON.parse(weights.slope)
const time=new TimeModel(read('../../temporal_vote/time.json'))
const vertical=await loadVertical(weights.causal,weights.pressure)
export const arms=['base','end','slope','both','late','plus','confirm']
export async function stations(visitor){
  await load(app,()=>{},async (key,api)=>{
    const cfg=key==='gangnam'?gangnamConfig({floor:'G'},api.make,api.map,api.scene,api.surfaces.gangnamSurface,api.stationFareZoneAt)
      :interchangeConfig(key,{p:[0,0,0]},api.engine,api.surfaces.interchangeSurface)
    const id={gangnam:'st-0222',ddp:'st-0205',wangsimni:'st-0208'}[key]
    await visitor(key,cfg,cfg.links.filter(l=>l.kind==='stairs'),(start,input,what)=>pair(cfg,start,id,input,what))
  })
}
export function experiment(name,extra=[]){
  const source=()=>Object.fromEntries(['PLAN.md','CONFIRM.md','confirm.mjs','LATE.md','late.mjs','arrival.mjs','session.mjs','harness.mjs','../velocity/guarded.json',
    '../velocity/context.mjs','../velocity/speed.mjs','../velocity/station.mjs','../../temporal_vote/time.json',name+'.mjs',...extra].map(f=>[f,check(f)]))
  const report={synthetic:true,fieldVerified:false,deployed:false,source:source(),models:prior.models,stations:{},total:{}}
  return [report,()=>{
    verify()
    assert.deepEqual(source(),report.source)
    const file=name+'.json'
    if(process.argv.includes('--save'))writeFileSync(at(file),JSON.stringify(report,null,2)+'\n',{flag:'wx'})
    else assert.deepEqual(report,read(file))
  }]
}

// Same raw phone packets for every alternative. The barometric/lift
// classifier is independent of the scene and is evaluated once, in order.
function pair(cfg,start,station,input,what=arms){
  const states=[],motion=[]
  const rec=vertical.newSession()
  function run(arm){
    const late=arm==='late'||arm==='plus'||arm==='confirm'
    const use=arm==='slope'||arm==='both'||arm==='plus'||arm==='confirm',endpoint=arm==='end'||arm==='both'||late
    let i=0,tick=0,control=null
    const transitions=[]
    const local=cfg.open(start)
    const unit=planarUnit(station,local.point,{name:start.floor,code:levelCode(start.floor)},local)
    const feed={newSession:()=>({update(b){
      if(i===states.length)states.push(rec.update(b))
      const e=states[i++]
      assert.equal(e.seconds,b.seconds)
      return {...e}
    },close(){assert.equal(i,states.length)}})}
    const bridge=new Bridge({token:1,station,create:()=>({unit,heading:input.heading,pace,weights:time}),
      decorate(w,s){
        // Before any corrections, displacement depends on phone data alone.
        const raw=w.sensor
        w.sensor={step(batch){
          if(tick===motion.length)motion.push([batch.seconds,raw.step(batch)])
          const [now,q]=motion[tick++]
          assert.equal(batch.seconds,now)
          return q?{...q,delta:q.delta.slice()}:null
        }}
        if(use)control=w.sensor=new ContextMotion(w.sensor,coef,true)
        return (endpoint?arrival:decorate)(w,s,cfg,feed,{locomotion,stride:true,axis:new Axis(),policy:'bothEnds',
          Detector:arm==='confirm'?Confirmation:late?LastArrival:undefined,
          observe:r=>{
            control?.observe(r)
            if(r.result.state==='arrived')transitions.push(r.result.link)
          }})
      }})
    bridge.accept({token:1,kind:'start',baro:true})
    const output=[]
    for(const packet of input.events)output.push(...bridge.accept(packet))
    bridge.end()
    assert.equal(tick,motion.length)
    return {output,diag:{transitions,changed:control?.changes??0}}
  }
  try{
    const runs=Object.fromEntries(what.map(k=>[k,run(k)]))
    for(const [a,b] of [['base','end'],['slope','both']]){
      if(!runs[b]||!runs[a])continue
      const y=runs[b].output,x=runs[a].output
      assert.equal(x.length,y.length)
      if(!y.some(o=>o.recoveredEnd)){
        // The extra branch can delay unknown. It must never change any mapped fix.
        for(let i=0;i<x.length;i++)if(y[i].status==='mapped'||x[i].status==='mapped')assert.deepEqual(y[i],x[i])
      }
    }
    return runs
  }finally{rec.close()}
}
