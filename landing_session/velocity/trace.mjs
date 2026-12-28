// Repeat only the 0.5 m/s scene to identify where a live candidate stopped.
// None of the diagnostic comparisons are used to steer the movement.
import {createHash} from 'node:crypto'
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {resolve,join} from 'node:path'
import {ContextMotion} from './context.mjs'
import {stimulus,assess,reference} from './station.mjs'
import {gangnamConfig,interchangeConfig} from '../config.mjs'
import {load} from '../../mobile_links/load.mjs'
import {Axis} from '../../app_stream/axis.mjs'
import {Bridge,planarUnit} from '../../app_stream/receiver.mjs'
import {levelCode} from '../../station_system/tracking.mjs'
import {decorate} from '../walk.mjs'
import {decode} from '../../stride_bridge/live.mjs'
import {loadVertical} from '../../vertical_feed/live.mjs'
import {TimeModel} from '../../temporal_live/live.mjs'
const hash=b=>createHash('sha256').update(b).digest('hex')
const at=f=>new URL(f,import.meta.url)
const read=f=>JSON.parse(readFileSync(at(f)))
const pin=f=>hash(readFileSync(at(f),'utf8').replaceAll('\r\n','\n'))
const app=resolve(process.argv[2]),root=join(process.env.JIHAGIL_DATA,'vertical_modes')
const ref=read('guarded.json')
reference()
for(const [f,h] of Object.entries(ref.source))assert.equal(pin(f),h)
for(const [f,h] of Object.entries(read('../../mobile_links/report.json').source.app))
  assert.equal(hash(readFileSync(join(app,f))),h)
function model(k,name){
  const b=readFileSync(name?join(root,name):process.argv[3])
  assert.equal(hash(b),ref.models[k])
  return b
}
const pace=decode(model('pace')),weights=new TimeModel(read('../../temporal_vote/time.json'))
const slope=JSON.parse(model('slope','landing-slope-v1.json'))
const locomotion=JSON.parse(model('walk','landing-walk-4s-v1.json'))
const vertical=await loadVertical(model('causal','lift-causal-v1.bin'),model('pressure','lift-pressure-v1.bin'))
function record(cfg,link,station){
  const a=link.from.point,point=link.to.point.map((x,i)=>i===1?x:a[i]+1.6*(x-a[i]))
  const input=stimulus({from:link.from,to:{point}},'slow')
  const start=link.from,local=cfg.open(start),floor={name:start.floor,code:levelCode(start.floor)}
  const unit=planarUnit(station,local.point,floor,local)
  let motion
  const logs=[]
  const b=new Bridge({token:1,station,create:()=>({unit,pace,weights,heading:input.heading}),
    decorate:(w,s)=>{
      motion=w.sensor=new ContextMotion(w.sensor,slope,true)
      return decorate(w,s,cfg,vertical,{locomotion,axis:new Axis(),stride:true,policy:'bothEnds',observe:r=>{
        motion.observe(r)
        logs.push({state:r.result.state,c:r.candidates.map(v=>({link:v.link,active:!!v.active,
          along:v.along,run:v.run,travel:v.travel,compatible:!!v.compatible,
          remaining:Math.hypot(v.p[0]-v.link.to.point[0],v.p[2]-v.link.to.point[2]),
          conflict:!!v.classified&&!v.walking,ready:!!v.ready}))})
      }})
    }})
  b.accept({token:1,kind:'start',baro:true})
  const output=input.events.flatMap(e=>b.accept(e))
  b.end()
  const row=assess(link,'slow',input,{output,diag:{}})
  const history=logs.map(x=>x.c.filter(o=>o.link===link)).filter(g=>g.length)
  const end=logs.at(-1).c.filter(o=>o.link===link)
  const left=history.at(-1)??[]
  let stage=row.status
  if(!row.hit){
    if(!history.length)stage='neverSeeded'
    else if(!history.some(g=>g.some(p=>p.active)))stage='neverActive'
    else if(!end.length)stage=left.every(o=>o.along>=o.run-1.2)?'removedNearEnd':'removedBeforeEnd'
    else if(!end.some(v=>v.compatible))stage='heightIncompatible'
    else if(end.every(v=>v.remaining>1.2||v.along<.65*v.run))stage='horizontalOutside'
    else if(end.every(v=>v.conflict))stage='liftConflict'
    else if(end.some(v=>v.ready))stage='otherGate'
    else stage='notReady'
  }
  return {stage,status:row.status,changed:+!!motion.changes,ticks:motion.changes,mm:Math.round(motion.removed*1000),
    evidence:link.directionKnown&&!link.simulationOnly&&link.provenance!=='inferred'?'eligible':'restricted'}
}
const diag={synthetic:true,fieldVerified:false,source:{'trace.mjs':pin('trace.mjs'),'guarded.json':pin('guarded.json')},stations:{}}
await load(app,()=>{},async (key,api)=>{
  const cfg=key==='gangnam'?gangnamConfig({floor:'G'},api.make,api.map,api.scene,api.surfaces.gangnamSurface,api.stationFareZoneAt)
    :interchangeConfig(key,{p:[0,0,0]},api.engine,api.surfaces.interchangeSurface)
  const id={gangnam:'st-0222',ddp:'st-0205',wangsimni:'st-0208'}[key]
  const rows=cfg.links.filter(x=>x.kind==='stairs').map(x=>record(cfg,x,id))
  const counts=k=>rows.reduce((v,x)=>{v[x[k]]=(v[x[k]]??0)+1;return v},{})
  const expected=ref.bounded.stations[key].extraSlow
  assert.equal(rows.length,expected.n)
  assert.equal(counts('status').hit??0,expected.after)
  for(const k of ['changed','ticks','mm'])assert.equal(rows.reduce((s,d)=>s+d[k],0),expected[k])
  const o={stage:counts('stage'),status:counts('status'),evidence:counts('evidence')}
  console.log(key,o)
  diag.stations[key]=o
})
if(process.argv.includes('--save'))writeFileSync(at('trace.json'),JSON.stringify(diag,null,2)+'\n',{flag:'wx'})
else assert.deepEqual(diag,read('trace.json'))
