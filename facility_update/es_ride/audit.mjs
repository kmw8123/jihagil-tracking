import {writeFileSync,existsSync} from 'node:fs'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {createHash} from 'node:crypto'
import {visitGangnam} from '../gangnam_check/run.mjs'
import {synthetic} from '../gangnam_check/controls.mjs'
import {strictMobile} from '../strict_probe.mjs'
import {gangnamConfig} from '../../landing_session/config.mjs'
import {distance} from '../surface.mjs'
import {corrected} from '../es_inventory/capture.mjs'
import {coast} from './model.mjs'

const read=s=>JSON.parse(readFileSync(new URL(s,import.meta.url)))
const prior=read('../calibration.json').prior
const app=s=>read('../../../station-guide/'+s)
const geometry=JSON.parse(execFileSync('python',['-B',fileURLToPath(new URL('../es_inventory/verify.py',import.meta.url))]))
assert.equal(geometry.directSigns,3)
const before=read('../maps/summary.json')
const report={simulated:true,fieldVerified:false,operationVerified:false,appChanged:false,
    geometry,stations:{},walks:0,exposed:0,usedSigns:0,uniquePrefixes:0,profiles:{}}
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
const used=new Set(),prefixes=new Set()
const base=await visitGangnam(({world,trace,events})=>{
  const {inventory,c}=world
  const lanes=candidates(world)
  const origin={point:trace[0].point.slice(),floor:trace[0].floor,paid:trace[0].paid}
  const cfg=gangnamConfig(origin,c.make,c.map,c.scene,c.surfaces.gangnamSurface,c.stationFareZoneAt)
  const probe=strictMobile(cfg,inventory)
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
  for(const [profile,sign] of [['standard',0],['plus',1],['minus',-1]]){
    const data=feed(obs,sign)
    const still=data.map((q,i)=>labels[i].inside?{...q,delta:[0,0]}:q)
    const shifted=data.map((q,i)=>labels[i].inside||labels[i-1]?.inside?{...q,delta:[0,0]}:q)
    const lag=still.map((q,i)=>({...q,pressure:data[Math.max(i-1,0)].pressure}))
    const options={still,shifted,lag,withoutOtherDoors:still}
    if(!sign)Object.assign(options,{
      missingPressure:still.map((q,i)=>({...q,pressure:i===1?null:q.pressure})),
      constantPressure:still.map(q=>({...q,pressure:1000})),
      opposite:still.map(q=>({...q,pressure:1e6/q.pressure})),
      noExit:still.map((q,i)=>labels.slice(0,i).some(v=>v.inside)?{...q,delta:[0,0]}:q),
      reversed:still.map(q=>({...q,delta:q.delta.map(v=>-v)})),
      noWalk:still.map(q=>({...q,delta:[0,0]})),
      spike:still.map((q,i)=>({...q,pressure:i===25?1000.15:1000})),
      reverseAfter:still.map((q,i)=>!labels[i].inside&&labels[i-1]?.inside||labels.slice(0,i).some(v=>v.inside)
        ?{...q,delta:q.delta.map(v=>-v)}:q)
    })
    for(const [kind,rows] of Object.entries(options)){
      const detect=xs=>coast(origin,xs,prior,probe,lanes,inventory.links,kind==='withoutOtherDoors')
      const hit=detect(rows)
      const z=report.profiles[profile]??={}
      const m=z[kind]??={target:0,others:0,otherAlerts:0,early:0,wrong:0,late:0,missing:0,onTime:0,hit3:0,hit5:0,noSurface:0}
      if(hit)assert.deepEqual(hit,detect(rows.slice(0,1+hit.ms/500)))
      if(!direct.length){m.others++;if(hit)m.otherAlerts++;continue}
      m.target++
      if(!hit)m.missing++
      else if(hit.ms<arrived)m.early++
      else if(hit.lane.id!==direct[0].id)m.wrong++
      else if(hit.ms>stop)m.late++
      else{
        m.onTime++
        const fix=corrected(hit,rows,stop,probe)
        const ref=labels[stop/500]
        if(!fix)m.noSurface++
        else if(fix.floor===ref.floor&&fix.paid===ref.paid){
          const d=distance(ref.xyz,fix.point)
          m.hit3+=+(d<=3)
          m.hit5+=+(d<=5)
        }
      }
    }
  }
})
assert.deepEqual(base,read('../gangnam_check/summary.json'))
report.usedSigns=used.size
report.uniquePrefixes=prefixes.size
assert.equal(report.exposed,12)
assert.equal(report.uniquePrefixes,3)
assert.equal(report.usedSigns,3)
const file=new URL('./result.json',import.meta.url)
if(existsSync(file))assert.deepEqual(read('./result.json'),report)
else writeFileSync(file,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
for(const [p,o] of Object.entries(report.profiles))for(const [k,t] of Object.entries(o))
  console.log(p,k,t.early,t.onTime,t.hit5,t.noSurface,t.otherAlerts)
