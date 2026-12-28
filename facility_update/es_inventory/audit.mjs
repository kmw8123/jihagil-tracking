import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {createHash} from 'node:crypto'
import {visitGangnam} from '../gangnam_check/run.mjs'
import {synthetic} from '../gangnam_check/controls.mjs'
import {strictMobile} from '../strict_probe.mjs'
import {gangnamConfig} from '../../landing_session/config.mjs'
import {advance,distance} from '../surface.mjs'
import {detect,corrected} from './capture.mjs'

const read=s=>JSON.parse(readFileSync(new URL(s,import.meta.url)))
const prior=read('../calibration.json').prior
const app=s=>read('../../../station-guide/'+s)
const geometry=JSON.parse(execFileSync('python',['-B',fileURLToPath(new URL('./verify.py',import.meta.url))]))
assert.equal(geometry.directSigns,3)
const before=read('../maps/summary.json')
const report={simulated:true,fieldVerified:false,operationVerified:false,appChanged:false,
    geometry,stations:{},walks:0,exposed:0,usedSigns:0,uniquePrefixes:0,profiles:{},controls:{}}
for(const key of ['ddp','wangsimni']){
  const raw=app('src/data/'+key+'.json').edges.filter(e=>e.kind==='escalator')
  assert(raw.every(r=>Object.keys(r).sort().join(',')==='a,b,kind,width'))
  const map=before.primary[key==='ddp'?'st-0205':'st-0208'].escalator
  assert.equal(map.n,raw.length*2)
  report.stations[key]={rawEdges:raw.length,oneWay:0,generatedDirections:map.n,eligible:map.eligible}
}
const registered=app('public/position-lab-map.json').connectors.filter(q=>q.movement==='escalator')
const down=registered.filter(q=>q.travel_direction==='down')
assert.equal(down.length,geometry.directSigns)
function candidates(world){
  const {inventory,c}=world
  const entries=inventory.links.filter(l=>l.kind==='escalator')
  assert(entries.every(l=>!l.directionKnown&&!l.eligible&&!l.operationVerified&&!l.routeEligible))
  const direct=down.map(q=>{
    const l=entries.find(x=>x.id===q.id)
    assert(l&&!l.simulationOnly&&l.provenance==='inferred'&&l.from.floor==='G'&&l.to.floor==='B1')
    assert(l.fromSupport.roundTrip&&l.toSupport.roundTrip&&l.fromSupport.axial&&l.toSupport.axial)
    assert.deepEqual(l.from.point,q.path_xyz[0])
    assert.deepEqual(l.to.point,q.path_xyz.at(-1))
    assert.deepEqual(c.map.connectors.find(x=>x.id===q.id).path_xyz,q.path_xyz)
    return {...l,path:q.path_xyz}
  })
  report.stations.gangnam={generatedDirections:entries.length,eligible:0,
    simulationOnly:entries.filter(l=>l.simulationOnly).length,arrowExperiment:direct.length}
  return direct
}

function feed(obs,sign=0){
  const angle=prior.angle_rad*sign,k=Math.exp(sign*prior.speed_log)
  const a=k*Math.cos(angle),b=k*Math.sin(angle)
  return obs.map(({ms,dX,dZ,hPa})=>({ms,delta:[a*dX-b*dZ,b*dX+a*dZ],pressure:hPa}))
}
function dead(origin,obs,stop){
  let p=origin.point
  for(const x of obs)if(x.ms<=stop)p=advance(p,x.delta)
  return p
}
const used=new Set(),prefixes=new Set()
const base=await visitGangnam(({world,trace,events})=>{
  const {inventory,c}=world
  const lanes=candidates(world)
  const origin={point:trace[0].point.slice(),floor:trace[0].floor,paid:trace[0].paid}
  const cfg=gangnamConfig(origin,c.make,c.map,c.scene,c.surfaces.gangnamSurface,c.stationFareZoneAt)
  const probe=strictMobile(cfg,inventory)
  const infer=obs=>detect(origin,obs,prior,probe,lanes,inventory.links,!process.argv.includes('--initial'),
      !process.argv.includes('--initial')&&!process.argv.includes('--height'))
  const {obs,labels}=synthetic(trace)
  assert.deepEqual(obs,synthetic(trace.map(({point,sec})=>({point,sec}))).obs)
  const direct=events.filter(e=>lanes.some(l=>l.id===e.id))
  assert(direct.length<=1)
  report.walks++
  let stop,arrived
  if(direct.length){
    report.exposed++
    used.add(direct[0].id)
    const i=direct[0].frame
    assert(trace[i].land&&trace[i].floor==='B1')
    arrived=Math.ceil(trace[i].sec*6-1e-8)*500
    stop=arrived+5000
    assert(stop<=obs.at(-1).ms)
    prefixes.add(createHash('sha256').update(JSON.stringify(obs.slice(0,1+arrived/500))).digest('hex'))
  }
  for(const [profile,sign] of [['asGenerated',0],['plus',1],['minus',-1]]){
    const data=feed(obs,sign)
    const hit=infer(data)
    if(hit)assert.deepEqual(infer(data.slice(0,1+hit.ms/500)),hit)
    const t=report.profiles[profile]??={attempts:0,otherWalks:0,falseOnOther:0,early:0,wrongLane:0,
      late:0,missing:0,onTime:0,rawHorizontal3:0,rawHorizontal5:0,correctedJoint3:0,correctedJoint5:0,unavailable:0}
    if(!direct.length){
      t.otherWalks++
      if(hit)t.falseOnOther++
      continue
    }
    t.attempts++
    const ref=labels[stop/500]
    assert.equal(ref.floor,'B1')
    assert(!ref.inside)
    const err=distance(ref.xyz,dead(origin,data,stop))
    if(err<=3)t.rawHorizontal3++
    if(err<=5)t.rawHorizontal5++
    if(!hit)t.missing++
    else if(hit.ms<arrived)t.early++
    else if(hit.lane.id!==direct[0].id)t.wrongLane++
    else if(hit.ms>stop)t.late++
    else{
      t.onTime++
      const fix=corrected(hit,data,stop,probe)
      if(!fix)t.unavailable++
      else if(fix.floor===ref.floor&&fix.paid===ref.paid){
        const d=distance(ref.xyz,fix.point)
        if(d<=3)t.correctedJoint3++
        if(d<=5)t.correctedJoint5++
      }
    }
  }
  const standard=feed(obs)
  for(const [key,changed] of [
    ['constantPressure',standard.map(q=>({...q,pressure:1000}))],
    ['oppositePressure',standard.map(q=>({...q,pressure:1e6/q.pressure}))],
    ['noSteps',standard.map(q=>({...q,delta:[0,0]}))],
    ['reversedMotion',standard.map(q=>({...q,delta:q.delta.map(x=>-x)}))],
    ['ridingStill',standard.map((q,j)=>labels[j].inside?{...q,delta:[0,0]}:q)]
  ]){
    const t=report.controls[key]??={trials:0,proposals:0,onTarget:0}
    const hit=infer(changed)
    t.trials++
    if(hit){
      t.proposals++
      if(direct.length&&hit.lane.id===direct[0].id&&hit.ms>=arrived&&hit.ms<=stop)t.onTarget++
    }
  }
  assert(inventory.links.filter(l=>l.kind==='escalator').every(l=>!l.eligible&&!l.directionKnown))
})
assert.deepEqual(base,read('../gangnam_check/summary.json'))
report.usedSigns=used.size
report.uniquePrefixes=prefixes.size
console.log(JSON.stringify(report,null,2))
