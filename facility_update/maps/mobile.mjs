// Read the same post-merge app objects and isolated support engine as landing_session.
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {load} from '../../mobile_links/load.mjs'
import {landingView} from '../../link_evidence/view.mjs'
import {endpoint,gatePair,horizontal,link,station} from './shared.mjs'

export const mobileIds={gangnam:'st-0222',ddp:'st-0205',wangsimni:'st-0208'}
const read=k=>JSON.parse(readFileSync(new URL(k,import.meta.url)))
function check(root){
  const refs=read('../../mobile_links/report.json').source.app
  for(const [f,h] of Object.entries(refs)){
    const digest=createHash('sha256').update(readFileSync(resolve(root,f))).digest('hex')
    assert.equal(digest,h,'Pinned app has changed: '+f)
  }
}
function probe(from,to,step){
  const a=from.point,b=to.point,n=Math.ceil(horizontal(a,b)/.10)
  let transitions=0,paid=from.paid
  for(let k=0;k<=n;k++){
    const goal=a.map((v,i)=>v+(b[i]-v)*k/n)
    const next=step(goal,k)
    if(!next||horizontal(goal,next.point)>.026||Math.abs(next.point[1]-goal[1])>.35)return false
    if(next.paid!==paid){paid=next.paid;transitions++}
  }
  return transitions===1&&paid===to.paid
}
function gatesGangnam({scene,stationFareZoneAt:zone,make}){
  // Parsed catalog replaces older gate positions using stationFareCuts.
  const mover=make()
  const gates=scene.gatePassages
  assert.equal(gates.length,36)
  return gates.flatMap(g=>{
    const end=p=>endpoint(p,g.floor,zone(g.floor,p),null)
    const bankId=g.id.replace(/-lane-\d+$/,'')
    return gatePair({id:g.id,physicalId:g.id,bankId,provenance:'app-plan-lane',width:g.width,
      effectiveWidth:g.width-.43},end(g.a),end(g.b),false,(a,b)=>{
        let p
        return probe(a,b,(q,k)=>{
          const next=k?mover.move(p,{x:q[0]-p[0],z:q[2]-p[2]},g.floor):mover.reset(q,g.floor)
          if(!next?.grounded||next.blocked||next.level!==g.floor)return null
          p=next.point
          return {point:p,paid:zone(g.floor,p)}
        })
      })
  })
}
function gatesInterchange(engine){
  return engine.gates.flatMap(({s,center})=>{
    const end=n=>endpoint(engine.point(n),n.floor,n.paid,null)
    // s is the surveyed graph span. The engine tests a central lane and two offsets.
    return gatePair({id:s.id,physicalId:s.id,bankId:s.id,center:[...center],provenance:'schematic-gate-span',
      width:null,effectiveWidth:.70,laneOffsetsM:[-1.43,0,1.43]},end(s.from),end(s.to),s.link.oneWay,
      (a,b)=>{
        let p={p:a.point.slice(),floor:a.floor,paid:a.paid,crossings:0}
        return probe(a,b,q=>{
          p=engine.walk(p,q[0]-p.p[0],q[2]-p.p[2])
          return p&&p.floor===a.floor&&p.crossings<=1?{point:p.p,paid:p.paid}:null
        })
      })
  })
}
function vertical(item,meta,probed){
  const {id,kind,from,to,provenance,simulationOnly,directionKnown}=item
  const {physicalId,width}=meta.get(id)
  const [a,b]=probed.get(item)
  return link({id,physicalId,kind,from:endpoint(from.point,from.floor,from.paid,from.axis),
    to:endpoint(to.point,to.floor,to.paid,to.axis),width:width??null,
    direction:to.point[1]>from.point[1]?'up':'down',provenance,simulationOnly,directionKnown,
    observationOnly:!!item.observationOnly,fromSupport:a,toSupport:b},
    [simulationOnly&&'simulation-only',!directionKnown&&'direction-unverified',
     provenance==='inferred'&&'inferred',!a.roundTrip&&'from-unsupported',!b.roundTrip&&'to-unsupported'])
}

export async function mobile(root){
  check(root)
  const entries=new Map()
  await load(root,(key,inventory,support,levels,exits,engine,extra)=>{
    const meta=new Map()
    if(key==='gangnam'){
      for(const c of extra.map.connectors)meta.set(c.id,{physicalId:c.physical_connector_id??c.id,width:c.width})
    }else{
      for(const s of engine.connections)meta.set(s.id,{physicalId:s.id,width:s.link.width})
    }
    const compact=e=>{
      const {grounded,roundTrip,axial}=support(e)
      return {grounded,roundTrip,axial}
    }
    const probes=inventory.links.map(l=>[compact(l.from),compact(l.to)])
    entries.set(key,{inventory,meta,probes,gates:engine?gatesInterchange(engine):null})
  },(key,context)=>{
    if(key==='gangnam')entries.get(key).gates=gatesGangnam(context)
  })
  const list=[]
  for(const [key,id] of Object.entries(mobileIds)){
    const {inventory,probes,meta,gates}=entries.get(key)
    let raw=inventory.links
    if(key==='gangnam')raw=await landingView(raw,read('../../link_evidence/evidence.json'))
    const byLink=new Map(raw.map((l,i)=>[l,probes[i]]))
    const links=[...gates,...raw.map(l=>vertical(l,meta,byLink))]
    list.push(station(id,key,links,{source:'app-merged',excluded:inventory.excluded}))
  }
  check(root)
  return list
}
