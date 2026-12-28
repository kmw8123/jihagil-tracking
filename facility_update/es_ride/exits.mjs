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
import {walk} from './exit.mjs'
import {detect,corrected} from '../es_inventory/capture.mjs'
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
    const shorter=data.map((q,i)=>labels[i].inside&&labels[i+1]?.inside?{...q,delta:[0,0]}:q)
    const longer=data.map((q,i)=>labels[i].inside||labels[i-1]?.inside||labels[i-2]?.inside?{...q,delta:[0,0]}:q)
    const options={still,shifted,shorter,longer,lag,moving:data}
    if(!sign){
      Object.assign(options,{
        small:still.map((q,i)=>labels.slice(Math.max(0,i-8),i).some(l=>l.inside)?{...q,delta:q.delta.map(t=>t*.85)}:q),
        large:still.map((q,i)=>labels.slice(Math.max(0,i-8),i).some(l=>l.inside)?{...q,delta:q.delta.map(t=>t*1.15)}:q),
        flat:still.map(q=>({...q,pressure:1000})),reversed:still.map(q=>({...q,delta:q.delta.map(v=>-v)})),
        noExit:still.map((q,i)=>labels.slice(0,i).some(v=>v.inside)?{...q,delta:[0,0]}:q),
        stopped:still.map(q=>({...q,delta:[0,0]})),pulse:still.map((q,i)=>({...q,pressure:i===25?1000.15:1000}))
      })
    }
    for(const [kind,rows] of Object.entries(options)){
      const ac=coast(origin,rows,prior,probe,lanes,inventory.links)
      const moving=detect(origin,rows,prior,probe,lanes,inventory.links)
      const hit=ac&&moving?(ac.ms===moving.ms&&ac.lane.id!==moving.lane.id?null:
        ac.ms<=moving.ms?ac:moving):ac??moving
      const series=(report.profiles[profile]??={})[kind]??={}
      const slice=hit?rows.slice(0,1+hit.ms/500+20):[]
      for(const arm of ['before','confirm','pool']){
        const m=series[arm]??={targets:0,others:0,falseOther:0,missing:0,late:0,early:0,wrong:0,onTime:0,
          hit3:0,hit5:0,absent:0,usedShift:0,retained:0,continued:0}
        const out=arm==='before'?null:walk(hit,slice,probe,arm==='pool')
        const first=out?out[0]:hit
        if(out?.length){
          assert.deepEqual(walk(hit,slice.slice(0,1+first.ms/500),probe,arm==='pool'),[first])
          for(let j=1;j<out.length;j++)assert.ok(distance(out[j-1].point,out[j].point)<=1.5)
        }
        if(!direct.length){
          m.others++
          if(first)m.falseOther++
          continue
        }
        m.targets++
        if(!first){m.missing++;continue}
        if(first.ms<arrived){m.early++;continue}
        if(hit.lane.id!==direct[0].id){m.wrong++;continue}
        if(first.ms>stop){m.late++;continue}
        m.onTime++
        const fix=out?out.find(t=>t.ms===stop):corrected(hit,rows,stop,probe)
        const ref=labels[stop/500]
        if(!fix){m.absent++;continue}
        if(fix.f)m.usedShift++
        if(ref.floor!==fix.floor||ref.paid!==fix.paid)continue
        const d=distance(ref.xyz,fix.point)
        m.hit3+=+(d<=3)
        m.hit5+=+(d<=5)
        if(out){
          const shown=out.filter(q=>q.ms<=stop)
          if(shown.length===1+(stop-first.ms)/500){
            m.continued++
            if(shown.every(q=>{
              const y=labels[q.ms/500]
              return !y.inside&&q.floor===y.floor&&q.paid===y.paid&&distance(q.point,y.xyz)<=5
            }))m.retained++
          }
        }
      }
    }
  }
})
assert.deepEqual(base,read('../gangnam_check/summary.json'))
report.usedSigns=used.size
report.uniquePrefixes=prefixes.size
assert.equal(report.uniquePrefixes,3)
for(const [p,o] of Object.entries(report.profiles))for(const [k,t] of Object.entries(o)){
  const ref=read('result.json').profiles[p][k]
  if(ref){
    assert.equal(t.before.onTime,ref.onTime)
    assert.equal(t.before.hit5,ref.hit5)
    assert.equal(t.before.hit3,ref.hit3)
  }
  if(k==='moving'){
    assert.equal(t.before.hit5,4)
    assert.equal(t.before.early,4)
  }
  console.log(p,k,t.before.hit5,t.confirm.hit5,t.pool.hit5,t.pool.early,t.pool.retained,t.pool.falseOther)
}
const file=new URL('./exits.json',import.meta.url)
if(existsSync(file))assert.deepEqual(read('./exits.json'),report)
else writeFileSync(file,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
