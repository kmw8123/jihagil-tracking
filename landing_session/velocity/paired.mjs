import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync,writeFileSync} from 'node:fs'
import {resolve,join} from 'node:path'
import {stimulus,assess,reference} from './station.mjs'
import {ContextMotion} from './context.mjs'
import {load} from '../../mobile_links/load.mjs'
import {gangnamConfig,interchangeConfig} from '../config.mjs'
import {decorate} from '../walk.mjs'
import {Axis} from '../../app_stream/axis.mjs'
import {levelCode} from '../../station_system/tracking.mjs'
import {Bridge,planarUnit} from '../../app_stream/receiver.mjs'
import {TimeModel} from '../../temporal_live/live.mjs'
import {decode} from '../../stride_bridge/live.mjs'
import {loadVertical} from '../../vertical_feed/live.mjs'

const at=f=>new URL(f,import.meta.url)
const digest=b=>createHash('sha256').update(b).digest('hex')
const read=f=>JSON.parse(readFileSync(at(f),'utf8'))
const old=reference(),prior=read('station.json'),source=()=>Object.fromEntries(
 ['context.mjs','paired.mjs','CONTEXT.md','station.json','station.mjs','speed.mjs','fit.json']
 .map(f=>[f,digest(readFileSync(at(f),'utf8').replaceAll('\r\n','\n'))]))
const app=resolve(process.argv[2]),root=join(process.env.JIHAGIL_DATA,'vertical_modes')
function verifyApp(){
  for(const [file,hash] of Object.entries(read('../../mobile_links/report.json').source.app))
    assert.equal(digest(readFileSync(join(app,file))),hash,file)
}
verifyApp()
const weights={pace:readFileSync(process.argv[3])}
for(const [k,file] of Object.entries({walk:'landing-walk-4s-v1.json',slope:'landing-slope-v1.json',
    causal:'lift-causal-v1.bin',pressure:'lift-pressure-v1.bin'}))weights[k]=readFileSync(join(root,file))
for(const [k,b] of Object.entries(weights))assert.equal(digest(b),prior.models[k])
assert.equal(prior.models.slope,read('fit.json').model)
const pace=decode(weights.pace),locomotion=JSON.parse(weights.walk),coef=JSON.parse(weights.slope)
const time=new TimeModel(read('../../temporal_vote/time.json'))
const vertical=await loadVertical(weights.causal,weights.pressure)
const report={source:source(),models:prior.models,synthetic:true,fieldVerified:false,stations:{},total:{},bounded:{stations:{},total:{}}}
const profiles=[...old.profiles,'extraSlow']
function signal(link,name){
  if(name!=='extraSlow')return stimulus(link,name)
  const a=link.from.point
  const point=link.to.point.map((x,i)=>i===1?x:a[i]+1.6*(x-a[i]))
  return stimulus({from:link.from,to:{point}},'slow')
}
function pair(cfg,start,station,input){
  const states=[]
  const rec=vertical.newSession()
  function run(use,bounded=false){
    let i=0,control=null
    const local=cfg.open(start)
    const unit=planarUnit(station,local.point,{name:start.floor,code:levelCode(start.floor)},local)
    const feed={newSession:()=>({update(b){
      if(!use)states.push(rec.update(b))
      const e=states[i++]
      assert.equal(e.seconds,b.seconds)
      return {...e}
    },close(){assert.equal(i,states.length)}})}
    const bridge=new Bridge({token:1,station,create:()=>({unit,heading:input.heading,pace,weights:time}),
      decorate(w,s){
        if(use)control=w.sensor=new ContextMotion(w.sensor,coef,bounded)
        return decorate(w,s,cfg,feed,{locomotion,stride:true,axis:new Axis(),policy:'bothEnds',
          observe:use?r=>control.observe(r):undefined})
      }})
    bridge.accept({token:1,kind:'start',baro:true})
    const output=[]
    for(const packet of input.events)output.push(...bridge.accept(packet))
    bridge.end()
    return {output,diag:{changed:control?.changes??0,removed:control?.removed??0}}
  }
  const a=run(false),b=run(true),c=run(true,true)
  rec.close()
  if(!b.diag.changed)assert.deepEqual(a.output,b.output)
  if(!c.diag.changed)assert.deepEqual(a.output,c.output)
  return [a,b,c]
}
function score(group,profile,a,b){
  const row=group[profile]??={n:0,before:0,after:0,changed:0,ticks:0,lost:0,gained:0,lost3:0,
    early:0,wrong:0,alarms:0,mm:0}
  row.n++
  row.before+=Number(a.hit);row.after+=Number(b.hit)
  row.changed+=Number(!!b.diag.changed);row.ticks+=b.diag.changed
  row.mm+=Math.round(1000*b.diag.removed)
  row.lost+=Number(a.hit&&!b.hit);row.gained+=Number(!a.hit&&b.hit)
  row.lost3+=Number(a.three&&!b.three)
  row.early+=Number(b.early);row.wrong+=Number(b.wrong);row.alarms+=Number(b.alarms)
}
await load(app,()=>{},async (key,api)=>{
  const cfg=key==='gangnam'?gangnamConfig({floor:'G'},api.make,api.map,api.scene,api.surfaces.gangnamSurface,api.stationFareZoneAt)
    :interchangeConfig(key,{p:[0,0,0]},api.engine,api.surfaces.interchangeSurface)
  const id={gangnam:'st-0222',ddp:'st-0205',wangsimni:'st-0208'}[key]
  const station=report.stations[key]={},bounded=report.bounded.stations[key]={}
  for(const link of cfg.links.filter(l=>l.kind==='stairs')){
    for(const profile of profiles){
      const input=signal(link,profile)
      const runs=pair(cfg,link.from,id,input)
      const [a,b,c]=runs.map(r=>assess(link,profile==='extraSlow'?'slow':profile,input,r))
      for(const target of [station,report.total])score(target,profile,a,b)
      for(const target of [bounded,report.bounded.total])score(target,profile,a,c)
    }
  }
  for(const profile of old.profiles){
    const before=prior.stations[key][profile].stride
    assert.equal(station[profile].before,before.hit??0)
    assert.equal(station[profile].n,before.trials)
  }
  console.log(key,profiles.map(k=>[k,station[k].changed,station[k].lost,station[k].gained]))
})
verifyApp()
assert.deepEqual(source(),report.source)
for(const q of Object.values(report.total))assert.equal(q.n,116)
const file=at('guarded.json')
if(process.argv.includes('--save'))writeFileSync(file,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
else assert.deepEqual(report,read('guarded.json'))
console.log(report.bounded.total)
