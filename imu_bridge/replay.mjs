import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {createInterface} from 'node:readline'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {source,json,hash} from '../station_system/source.mjs'
import {extended,primary} from '../station_system/inventory.mjs'
import {gangnam} from '../station_system/gangnam.mjs'
import {cellSurface,interchangeSurface,gap} from '../station_system/tracking.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {WalkSession} from './live.mjs'
import {decode} from '../stride_bridge/live.mjs'

const path=k=>fileURLToPath(new URL(k,import.meta.url))
const stamp=p=>hash(readFileSync(p,'utf8').replaceAll('\r\n','\n'))
const windows=[]
for await(const line of createInterface({input:process.stdin,crlfDelay:Infinity})){
  const rows=JSON.parse(line)
  assert.equal(rows.length,32)
  windows.push(rows)
}
assert.equal(windows.length,42)
const bytes=readFileSync(process.argv[3])
assert.equal(hash(bytes),'aa1042c36fce4669d483e67fce4e9cd188c42e38291191e8b567de4c35ee2c03')
const pace=decode(bytes),weights=new TimeModel(json(path('../temporal_vote/time.json')))
const app=await source(process.argv[2])
const base=app.path('artifacts/line1/dec25')
const pc=json(resolve(base,'pc-gates/manifest.json'))
const archive=json(path('../blocked_motion/audit.json')).stations
const edges=json(path('../sample_recovery/edges.json')).rows
const report={source:{},speed:hash(bytes),engine:pc.files['final.ts'],inputWindows:windows.length,
  total:{},stations:{},previous:[],fieldVerified:false}
for(const f of ['PLAN.md','replay.py','replay.mjs','live.mjs','input.mjs','../stride_bridge/live.mjs',
  '../height_guard/forecast.mjs','../height_guard/live.mjs','../surface_height/safe.mjs',
  '../station_system/tracking.mjs','../temporal_vote/time.json','../blocked_motion/audit.json'])
    report.source[f]=stamp(path(f))
const directions=['+X','+Z','-X','-Z']
let walk=0
function trial(start,env,map,rows,angle,stats){
  const unit=start()
  assert.ok(unit)
  const origin=unit.point.slice()
  const tracker=new WalkSession({pace,weights,app:env,map,unit,heading:angle*Math.PI/2})
  let max=0
  for(const row of rows){
    const r=tracker.step({station:unit.id,...row})
    if(!r)continue
    stats.ticks++
    assert.equal(r.fieldVerified,false)
    stats[r.status]=(stats[r.status]??0)+1
    if(r.motion==='missing')stats.sensorLoss++
    if(tracker.height&&tracker.tracker.altitude!==null)stats.pressureFrames++
    if(r.step>.00001)stats.advances++
    if(r.floor&&r.floor!==unit.floor)throw Error("Mismatched map and pose floor")
    max=Math.max(max,gap(origin,unit.point))
  }
  stats.trials++
  if(max>.1)stats.moving++
  return max>.1
}
async function check(st,env,w){
  const stats={origins:0,reachable:0,trials:0,moving:0,advances:0,ticks:0,sensorLoss:0,pressureFrames:0}
  const saved=archive.find(r=>r.id===st.id)?.origins??[]
  const hist=[]
  if(saved.length){
    const routes=(await env.loadWalkRoutes(st.id)).filter(r=>r.boarding)
    // One station may reuse the same exit number for a second access point.
    // Reconstruct the archived identity from all labels, level and menu count.
    const original=st.id==='st-0150'?env.read('artifacts/line1/st-0150/walk.before.json'):
       env.read('public/line1-physical',st.id,'walk.json')
    const groups=new Map()
    for(const r of routes){
      const q=original.routes[r.id]
      if(!q?.start)continue
      const i=w.map.nearest(q.start)
      if(i<0)continue
      if(!groups.has(i))groups.set(i,[])
      groups.get(i).push(r)
    }
    for(const old of saved){
      const match=[...groups].filter(([i,rs])=>{
        const names=new Set(rs.map(r=>r.boarding.startLabel??r.boarding.exit))
        return w.map.floor(i)===old.floor&&rs.length===old.checks.menus&&
          rs.filter(r=>r.boarding.mode==='normal').length===old.checks.normal&&
          rs.filter(r=>r.boarding.mode==='elevator').length===old.checks.elevator&&
          names.size===old.labels.length&&old.labels.every(n=>names.has(n))
      })
      assert.equal(match.length,1,st.id+' '+old.labels.join(' '))
      const [i,menus]=match[0]
      assert.ok(menus.every(r=>w.map.nearest(w.map.data.routes[r.id].start)===i),st.id+' moved origin')
      hist.push({start:i,prior:old})
    }
  }
  function examine(create,index){
    const rows=windows[walk++%windows.length]
    const success=directions.map((_,axis)=>trial(create,env,w.map,rows,axis,stats))
    stats.origins++
    if(success.some(Boolean))stats.reachable++
    for(const old of hist.filter(p=>p.start===index)){
      for(const attempt of old.prior.attempts){
        const axis=directions.indexOf(attempt.headings[0])
        assert.ok(axis>=0)
        report.previous.push({station:st.id,labels:old.prior.labels,firstAxis:attempt.headings[0],
          movedOnFirst:success[axis],directions:success.filter(Boolean).length})
      }
    }
  }
  if(w.map){
    for(const i of new Set(w.agents))examine(()=>cellSurface(env,w.map,i),i)
  }else{
    const g=w.engine?null:await gangnam(env,w.gates)
    try{
      for(const node of w.doc.nodes.filter(n=>n.kind==='exit'))
        examine(()=>g?g.begin(node.position,node.level):interchangeSurface(st.id,w.engine,node))
    }finally{g?.dispose()}
  }
  assert.equal(stats.ticks,stats.trials*16)
  assert.equal(stats.trials,stats.origins*4)
  report.stations[st.id]={digest:w.row.digest,...stats}
  for(const [k,v] of Object.entries(stats))report.total[k]=(report.total[k]??0)+v
}

try{
  const engine=resolve(base,'pc-check/final.ts')
  assert.equal(stamp(engine),report.engine)
  assert.equal(report.engine,'d0146ea378d84edd6a62f0db46e39919be0787dc7297d589f5e409f006d50161')
  const {StationSurface,stationFloorLabel}=await import(pathToFileURL(engine))
  for(const [n,st] of app.locations.entries()){
    if(st.key.startsWith('l1-')){
      const overlay=pc.stages[st.id]
      const env={...app,StationSurface,stationFloorLabel,
        path:(p,...a)=>overlay&&p==='public/line1-physical'?resolve(base,overlay[0],...a):app.path(p,...a)}
      const world=await extended(env,st)
      assert.equal(world.row.digest,overlay?.[1]??edges.find(row=>row.id===st.id).digest)
      await check(st,env,world)
    }else{
      await check(st,app,primary(app,st))
    }
    if((n+1)%20===0)console.log('processed',n+1,report.total.reachable,report.total.origins)
  }
  assert.equal(Object.keys(report.stations).length,105)
  assert.equal(report.previous.length,11)
  console.log(report.total,'historical starts',report.previous.filter(p=>p.directions>0).length)
  const target=path('stations.json')
  if(existsSync(target))assert.deepEqual(json(target),report)
  else writeFileSync(target,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
}finally{await app.close()}
