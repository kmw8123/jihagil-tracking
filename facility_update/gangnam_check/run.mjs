import assert from 'node:assert/strict'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {readFileSync,writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {source,hash} from '../../station_system/source.mjs'
import {load} from '../../mobile_links/load.mjs'
import {mobile} from '../maps/mobile.mjs'
import {testMouth,follow,needed} from './actor.mjs'

const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const file=name=>readFileSync(resolve(root,name))
const destinations={'홍대입구':'platform-gyodae','잠실':'platform-yeoksam','판교':'platform-yangjae','신사':'platform-sinsa'}
const inc=(o,k,n=1)=>o[k]=(o[k]??0)+n
const signature=()=>hash(Buffer.concat(['src/PositionLab.tsx','src/services/stationWalkPlanner.ts',
  'src/domain/positionLabTraversal.ts','src/domain/stationInteractionMap.ts','src/domain/stationFareZones.ts',
  'src/components/StationConnectorGeometry.ts','scripts/station-fare-audit.mjs','public/models/station-walk-costs.json',
  'src/data/stationSlopeStairs.json','public/models/gangnam-facility-access.json'].map(file)))
const auditReason=err=>{
  if(err.hold)return err.hold
  if(err.stack?.includes('station-fare-audit.mjs'))return 'fare-audit'
  throw err
}
async function functions(){
  const app=await source(root)
  const api={}
  try{
    for(const module of ['domain/positionLabTraversal','domain/stationInteractionMap',
      'domain/stationFareZones','domain/positionLabGatePassages','services/positionLabMovement',
      'components/StationConnectorGeometry','domain/positionLabSpeeds','services/stationWalkPlanner',
      'services/modelNavigation','data/registeredGangnam','domain/transit','domain/stationScreenDoors'])
      Object.assign(api,await app.load(module))
    return api
  }finally{await app.close()}
}

function inspect(world){
  const {inventory,c}=world
  const out={}
  for(const kind of ['stairs','escalator']){
    const raw=c.map.connectors.filter(v=>v.movement===kind)
    const links=inventory.links.filter(l=>l.kind===kind)
    const result=out[kind]={registered:raw.length,sameFloor:raw.filter(v=>v.from_floor===v.to_floor).length,
      kept:links.length,known:0,eligible:0,geometryOnly:0,inferred:0,supported:0,axial:0,sign:0,exact:0,
      mouths:0,frames:0,held:{}}
    for(const l of links){
      const conn=raw.find(v=>v.id===l.id)
      assert.ok(conn)
      if(l.directionKnown)result.known++
      if(l.eligible)result.eligible++
      if(l.simulationOnly)result.geometryOnly++
      if(l.provenance==='inferred')result.inferred++
      if(l.fromSupport.roundTrip&&l.toSupport.roundTrip)result.supported++
      if(l.fromSupport.axial&&l.toSupport.axial)result.axial++
      if(l.direction===conn.travel_direction)result.sign++
      if([l.from,l.to].every((e,i)=>e.axis&&e.floor===(i?conn.to_floor:conn.from_floor)&&
          e.point.every((v,k)=>v===conn.path_xyz.at(i?-1:0)[k])))result.exact++
      try{result.frames+=testMouth(world,conn,l);result.mouths++}
      catch(err){inc(result.held,auditReason(err))}
    }
    assert.equal(result.registered,result.sameFloor+result.kept)
    assert.equal(result.kept,result.sign);assert.equal(result.kept,result.exact)
  }
  return out
}

export async function visitGangnam(onWalk=()=>{}){
  const before=signature()
  const inventory=(await mobile(root)).find(s=>s.key==='gangnam')
  const api=await functions()
  let summary
  await load(root,()=>{},async(key,c)=>{
    if(key!=='gangnam')return
    const widths=new Map([...api.stationEscalatorWidths(c.map.connectors,c.scene)].map(([id,w])=>[id,Math.max(0,w*1.64/2.4/2-.245)]))
    const world={inventory,c,widths,api}
    const facilities=inspect(world)
    const starts=api.registeredGangnam.nodes.filter(v=>v.selectable&&v.id.startsWith('exit-'))
    assert.equal(starts.length,12)
    const navigator=await api.createModelNavigator(new Uint8Array(file('public/models/gangnam-navmesh.bin')),
      new Uint8Array(file('public/models/gangnam-navmesh-stepfree.bin')))
    const walkingCosts=JSON.parse(file('public/models/station-walk-costs.json')).costs
    const out={requested:0,planned:0,completed:0,gate:0,normalOnly:0,held:{},patterns:{},events:{},
      beforeEligible:0,steps:0,animated:0,contacts:0,maxSeam:0,maxFrame:0,maxDoor:0,used:{}}
    const tested={stairs:new Set(),escalator:new Set(),sameFloor:new Set()}
    process.stderr.write('Mouth audit '+JSON.stringify(facilities)+'\n')
    try{
      for(const start of starts)for(const [name,platform] of Object.entries(destinations)){
        out.requested++
        const line=['신사','판교'].includes(name)?'shinbundang':'line2'
        const opts=api.searchStations(name)
        const destinationId=(line==='shinbundang'?opts.find(s=>s.lines.includes(line)):opts[0]).id
        const plan=api.buildStationWalkPlan({start,destinationId,navigator,walkingCosts,
          map:c.map,catalog:c.scene,preferElevator:false})
        let replay,legs,pattern
        try{
          needed(plan.found&&plan.destinationId===destinationId,'no-plan')
          needed(plan.boarding?.platformId===platform&&plan.endNodeId===platform&&plan.boarding.firstLine===line,'platform')
          out.planned++
          legs=plan.legs.filter(q=>q.toFloor)
          needed(legs.length&&legs.every(l=>['stairs','escalator'].includes(l.kind)),'mode')
          out.normalOnly++
          const links=legs.map(q=>inventory.links.find(l=>l.id===q.connectorId&&q.floor===l.from.floor&&q.toFloor===l.to.floor))
          if(links.every(l=>l?.eligible&&l.directionKnown&&!l.simulationOnly))out.beforeEligible++
          for(const [i,l] of legs.entries())needed(l.floor===l.toFloor||links[i],'missing-conversion')
          pattern=[...new Set(legs.map(l=>l.kind))].sort().join('+')
          const dest=api.boardingDoorPoint(platform)
          needed(dest,'missing-door')
          replay=follow(world,start,plan,dest,line)
        }catch(err){inc(out.held,auditReason(err));continue}
        const {events,trace}=replay
        assert.deepEqual(events.filter(e=>e.kind!=='gate').map(e=>e.id),legs.map(l=>l.connectorId))
        for(const l of legs)tested[l.toFloor===l.floor?'sameFloor':l.kind].add(l.connectorId)
        inc(out.patterns,pattern)
        for(const e of events)inc(out.events,e.kind)
        out.gate++;out.completed++
        for(const k of ['steps','animated','contacts'])inc(out,k,replay[k])
        for(const [k,v] of [['maxSeam',replay.maxSeam],['maxFrame',replay.maxFrame],['maxDoor',replay.door]])
          out[k]=Math.max(out[k],Math.ceil(10000*v)/10000)
        // Offline only. Keep truth apart from any future model's input.
        await onWalk({world,events,trace})
      }
    }finally{navigator.dispose()}
    for(const k of Object.keys(tested))out.used[k]=tested[k].size
    summary={input:before,facilities,routes:out,operationPromotions:0,independentFieldWalks:0}
  })
  assert.equal(before,signature())
  return summary
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  try{
    const report=await visitGangnam()
    writeFileSync(new URL('summary.json',import.meta.url),JSON.stringify(report,null,2)+'\n')
    console.log(JSON.stringify(report))
  }catch(e){
    // No coordinates or identifiers in diagnostic output.
    console.error(e.name,e.code??'',e.stack?.split('\n').filter(l=>l.trim().startsWith('at ')).slice(0,4))
    process.exitCode=1
  }
}
