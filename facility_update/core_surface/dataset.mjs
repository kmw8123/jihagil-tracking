import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {source} from '../../station_system/source.mjs'
import {load} from '../../mobile_links/load.mjs'
import {gangnamConfig,interchangeConfig} from '../../landing_session/config.mjs'
import {mobile} from '../maps/mobile.mjs'
import {strictMobile} from '../strict_probe.mjs'
import {distance,vector} from '../surface.mjs'
import {root} from '../surface_set/run.mjs'
import {bridge,paid,bankIndex} from './grid.mjs'

const gap=(p,q)=>Math.hypot(...p.map((v,i)=>v-q[i]))
const require=(q,what)=>{if(!q){const e=Error(what);e.hold=true;throw e}}
const bump=(o,k,n=1)=>o[k]=(o[k]??0)+n
const unit=(a,b)=>vector(a,b).map(v=>v/(distance(a,b)||1))

// Offline truth generator, not an inference API. The Vite loader is closed
// before loading the movement engines. No route search is available to grid.
async function helpers(){
  const app=await source(root)
  try{
    const out={}
    for(const name of ['domain/interchange','domain/positionLabLiftAnimation','services/modelNavigation',
      'services/stationWalkPlanner','domain/transit','data/registeredGangnam','domain/stationScreenDoors'])
      Object.assign(out,await app.load(name))
    return out
  }finally{await app.close()}
}

function* interchangePlans(c,kind){
  const e=c.engine
  for(const a of e.starts.filter(n=>n.kind==='exit'&&!n.paid))
    for(const b of e.starts.filter(n=>n.kind==='platform'&&n.paid)){
      const plan=e.plan(a,b,kind==='elevator')
      if(!plan.found)continue
      const vertical=plan.legs.filter(l=>l.toFloor)
      if(!vertical.length||vertical.some(l=>l.kind!==kind))continue
      if(plan.legs.filter(l=>l.kind==='gate').length!==1)continue
      yield {start:{floor:a.floor,point:e.point(a),paid:a.paid},legs:plan.legs,goal:e.point(b),floor:b.floor}
    }
}

async function* gangnamPlans(c,api){
  const read=name=>readFileSync(join(root,'public/models',name))
  const navigator=await api.createModelNavigator(new Uint8Array(read('gangnam-navmesh.bin')))
  const walkingCosts=JSON.parse(read('station-walk-costs.json')).costs
  try{
    for(const a of api.registeredGangnam.nodes.filter(n=>n.id.startsWith('exit-')&&n.selectable)){
      for(const name of ['잠실','홍대입구','신사','판교']){
        const options=api.searchStations(name)
        const station=['신사','판교'].includes(name)?options.find(x=>x.lines.includes('shinbundang')):options[0]
        const plan=api.buildStationWalkPlan({start:a,navigator,walkingCosts,destinationId:station.id,
          map:c.map,catalog:c.scene,preferElevator:true})
        if(!plan.found||!plan.boarding?.platformId||!plan.legs.some(l=>l.kind==='elevator'))continue
        const goal=api.boardingDoorPoint(plan.boarding.platformId)
        if(!goal)continue
        yield {start:{floor:a.level,point:a.position,paid:c.stationFareZoneAt(a.level,a.position)},
          legs:plan.legs,goal,floor:plan.legs.at(-1).floor}
      }
    }
  }finally{navigator.dispose()}
}

function ride(api,c,l,point){
  const frames=[],stairs=l.kind==='stairs'
  const append=p=>{
    require(gap(frames.at(-1)??point,p)<.42,'frame-jump')
    frames.push(p.slice())
    require(frames.length<2000,'animation-timeout')
  }
  if(c.engine){
    const delta=unit(l.from.point,l.to.point)
    const s=api.nearby(c.engine,{floor:l.from.floor,paid:l.from.paid,p:point,crossings:0},
      stairs?'steps':'lift',undefined,delta)
    require(s&&s.id===l.id&&s.to.floor===l.to.floor,'entry-mismatch')
    let t=0
    while(t<1){
      // Half the game's nominal stair pace (1.5 m/s instead of 3).
      // Preserve every tick and let the app compute the full polyline.
      const frame=api.rideFrame({s,t,start:point},stairs?1/60:1/30,delta)
      require(frame.t>t&&!frame.back,'reverse')
      append(frame.p);t=frame.t
    }
  }else{
    const conn=c.map.connectors.find(v=>v.id===l.id)
    require(conn&&l.kind==='elevator','no-animation')
    const trip=api.createLiftJourney(conn,point)
    for(let i=1;;i++){
      const frame=api.sampleLiftJourney(trip,i/30)
      append(frame.position)
      if(frame.done)break
    }
  }
  require(frames.length>=2&&gap(frames.at(-1),l.to.point)<.001,'landing-gap')
  return frames
}

function runPlan(world,plan){
  const {cfg,inventory,rawProbe,c,api,bank}=world
  const {start,legs,goal,floor}=plan
  let local
  try{local=cfg.open(start)}catch{require(false,'unsupported-start')}
  require(!paid(start.paid)&&gap(start.point,local.point)<.30,'origin')
  let p={...start,point:local.point.slice()}
  const origin={...p,paid:false},events=[],truth=[],observations=[]
  const sections=[{start:origin,path:[]}]
  const counts={steps:0,frames:0,gate:0,stairs:0,elevator:0}
  function emit(point,delta,ref){
    require(Math.hypot(...delta)<=1.500001&&point.every(Number.isFinite),'speed')
    observations.push({ms:500*observations.length,delta,pressure:1000*Math.exp((origin.point[1]-point[1])/8434.5)})
    truth.push(ref?{...ref,paid:paid(ref.paid),point:point.slice()}:null)
  }
  const hold=n=>{for(let j=0;j<n;j++)emit(p.point,[0,0],p)}
  hold(7)
  for(const leg of legs){
    require(leg.floor===p.floor,'plan-floor')
    if(leg.toFloor){
      const link=inventory.links.find(l=>l.id===leg.connectorId&&l.from.floor===p.floor&&l.to.floor===leg.toFloor)
      require(link?.eligible&&link.directionKnown&&!link.simulationOnly&&!link.observationOnly,'unverified')
      require(link.kind===leg.kind&&link.from.paid===p.paid&&link.to.paid===p.paid,'entry-fare')
      require(gap(p.point,link.from.point)<=.30,'entry-gap')
      const surface=c.engine?c.surfaces.interchangeSurface(c.engine,{p:p.point,floor:p.floor,paid:p.paid,crossings:0}):
        c.surfaces.gangnamSurface(c.make(),c.map,c.scene,p.paid)
      require(surface.surface.connector(leg),'connector-refused')
      const frames=ride(api,c,link,p.point)
      counts.frames+=frames.length
      counts[link.kind]++
      let prev=p.point
      try{local=cfg.open(link.to)}catch{require(false,'unsupported-landing')}
      require(gap(local.point,frames.at(-1))<.10&&local.paid()===p.paid,'landing')
      require(rawProbe(link.to,[link.to.point]),'landing-unsupported')
      p={...link.to,point:local.point.slice()}
      sections.push({start:{point:p.point,floor:p.floor,paid:paid(p.paid)},path:[]})
      // Keep 30 Hz engine frames until the next sample. Do not pass cabin
      // displacements as footsteps or label moving intermediates as arrivals.
      for(let j=0;j<frames.length;j+=15){
        const done=j+15>=frames.length,point=done?p.point:frames[j+14]
        emit(point,link.kind==='elevator'?[0,0]:vector(prev,point),done?p:null)
        prev=point
      }
      events.push({kind:link.kind,link,sample:observations.length-1})
      continue
    }
    for(const target of leg.points){
      const begin=p.point,n=Math.ceil(distance(begin,target)/.6)
      for(let i=1;i<=n;i++){
        const next=begin.map((v,k)=>v+(target[k]-v)*i/n)
        const from=p.point,N=Math.max(1,Math.ceil(distance(from,next)/.10))
        for(let j=1;j<=N;j++){
          const to=from.map((v,k)=>v+(next[k]-v)*j/N)
          const pos=local.walk(p.point,to,p.floor)
          require(pos&&distance(pos,to)<.025&&gap(pos,p.point)<.30,'wall')
          counts.steps++
          const fare=local.paid()
          if(fare!==p.paid){
            const hit=rawProbe(p,[pos])
            require(!paid(p.paid)&&paid(fare)&&hit?.paid===fare&&hit.hits.length===1,'wrong-fare')
            const gate=inventory.links.find(g=>g.id===leg.connectorId&&g.kind==='gate'&&g.eligible&&
              g.from.paid===p.paid&&g.to.paid===fare&&g.from.floor===p.floor&&g.bankId===hit.hits[0].bankId)
            require(gate,'gate')
            counts.gate++
            events.push({kind:'gate',bankIndex:bank(gate.bankId),sample:observations.length})
          }
          p={point:pos,floor:p.floor,paid:fare}
          sections.at(-1).path.push(pos.slice())
        }
        emit(p.point,vector(from,p.point),p)
      }
    }
  }
  require(counts.gate===1&&paid(p.paid)&&p.floor===floor&&distance(p.point,goal)<.10,'goal')
  hold(8)
  return {origin,observations,truth,events,counts,sections}
}

// Evaluation-only independent surface replay. No tracker, no target field,
// no Y or floor provided after each section's initial supported position.
function controls(probe,sections,events){
  const out={sections:sections.length,supported:0,exactPaths:0,crossings:0,uniqueGates:0}
  for(const {start,path} of sections){
    const still=probe(start,[start.point])
    if(still&&!still.crossings&&still.paid===start.paid)out.supported++
    const result=probe(start,path.map(q=>[q[0],start.point[1],q[2]]))
    if(!result)continue
    out.exactPaths++
    out.crossings+=result.crossings
    for(const hit of result.hits)if(hit.bankId)out.uniqueGates++
  }
  require(events.filter(e=>e.kind==='gate').length===1,'gate-count')
  return out
}

export async function visitCore(onTrace,{limit=1,bridgeOptions,allow=()=>true,compileStation}={}){
  const maps=await mobile(root),api=await helpers(),summary={}
  await load(root,()=>{},async(key,c)=>{
    const inventory=maps.find(m=>m.key===key)
    const cfg=c.engine?interchangeConfig(key,c.engine.pose(c.engine.starts[0]),c.engine,c.surfaces.interchangeSurface):
      gangnamConfig(inventory.links[0].from,c.make,c.map,c.scene,c.surfaces.gangnamSurface,c.stationFareZoneAt)
    const rawProbe=strictMobile(cfg,inventory)
    const world={c,api,cfg,inventory,rawProbe}
    let graph
    if(compileStation&&c.engine){
      const p=c.engine.pose(c.engine.starts[0])
      const source=bridge(world,{point:p.p,floor:p.floor,paid:p.paid},bridgeOptions)
      graph=compileStation(c,api,source.map,source.probe)
    }
    const out=summary[key]={}
    for(const kind of ['elevator','stairs']){
      if(!allow(key,kind))continue
      const r=out[kind]={walks:0,attempts:0,held:{}}
      if(!inventory.links.some(l=>l.kind===kind&&l.eligible&&l.directionKnown)){
        bump(r.held,'no-eligible-direction');continue
      }
      const plans=c.engine?interchangePlans(c,kind):gangnamPlans(c,api)
      for await(const plan of plans){
        r.attempts++
        const bank=bankIndex(inventory)
        let row
        try{row=runPlan({...world,bank},plan)}
        catch(err){if(!err.hold)throw err;bump(r.held,err.message);continue}
        const {grid,map,probe}=bridge(world,row.origin,bridgeOptions)
        for(const [k,v] of Object.entries(row.counts))bump(r,k,v)
        const checks=controls(probe,row.sections,row.events)
        delete row.sections
        for(const [k,v] of Object.entries(checks))bump(r,k,v)
        await onTrace({grid,map,probe,mode:kind,...row,...(graph?{graph}:{})})
        if(++r.walks===limit)break
      }
    }
  })
  return summary
}
