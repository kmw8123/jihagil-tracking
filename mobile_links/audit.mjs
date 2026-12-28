import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {createHash} from 'node:crypto'
import {load} from './load.mjs'

const key=n=>new URL(n,import.meta.url)
const sha=p=>createHash('sha256').update(readFileSync(p)).digest('hex')
const root=resolve(process.argv[2]??'../station-guide')
const inputs=['public/position-lab-map.json','public/models/gangnam-isometric-catalog.json',
  'public/models/gangnam-facility-access.json','public/models/gangnam-display-surfaces.json',
  'public/models/gangnam-navmesh.bin','src/data/stationSlopeStairs.json',
  'src/data/ddp.json','src/data/wangsimni.json','src/domain/interchange.ts',
  'src/domain/stationInteractionMap.ts','src/domain/stationDisplaySurfaces.ts',
  'src/domain/stationFareZones.ts','src/domain/positionLab.ts','src/domain/isometricCatalog.ts',
  'src/services/positionLabMovement.ts','src/services/positionLabMovementClearance.ts',
  'src/services/positionLabGateMovement.ts','src/services/modelNavigation.ts',
  'src/services/stationSidewalkMovement.ts','src/domain/positionLabTraversal.ts']
const files=['links.mjs','support.mjs','load.mjs','audit.mjs','METHOD.md']
function hashes(){
  const make=(list,f)=>Object.fromEntries(list.map(k=>[k,sha(f(k))]))
  return {app:make(inputs,k=>resolve(root,k)),analysis:make(files,key)}
}
function count(a,fn){return a.filter(fn).length}
function hist(a,fn){
  const h={}
  for(const value of a){const k=fn(value);h[k]=(h[k]??0)+1}
  return h
}
function summarize(a){
  const rows=a.flatMap(r=>[r.from,r.to])
  return {links:a.length,paid:count(a,r=>r.link.from.paid!==false&&r.link.from.paid!=='outside'),
    knownDirection:count(a,r=>r.link.directionKnown),
    repeatedGeometry:count(a,r=>r.link.geometryPeers>0),simulationOnly:count(a,r=>r.link.simulationOnly),
    provenance:hist(a,r=>r.link.provenance),endpoints:rows.length,
    ground:count(rows,v=>v.grounded),bothGrounded:count(a,r=>r.from.grounded&&r.to.grounded),
    bothWalk:count(a,r=>r.from.roundTrip&&r.to.roundTrip),
    bothAxis:count(a,r=>r.from.axial&&r.to.axial),
    noAxis:count(a,r=>r.from.axial===null||r.to.axial===null),
    noAxisWalkBySource:hist(a.filter(r=>r.from.axial===false||r.to.axial===false),r=>r.link.provenance),
    maxProjectionMm:Math.round(1000*Math.max(0,...rows.filter(v=>v.grounded).map(v=>v.offsetM))),
    maxHeightSnapMm:Math.round(1000*Math.max(0,...rows.filter(v=>v.grounded).map(v=>v.heightM)))}
}
function inspect(name,{links,excluded},probe,heights,exits,engine,original){
  const results=links.map(link=>{
    assert.equal(link.from.paid,link.to.paid)
    assert.equal(link.fieldVerified,false)
    assert.equal(link.operationVerified,false)
    const from=probe(link.from),to=probe(link.to)
    return {link,from,to}
  })
  const endpoints=new Map(),failures=new Set(),multiples=new Set()
  const bins=Object.fromEntries(Object.keys(heights).map(k=>[k,{samples:0,maxOffsetMm:0,nearestConflict:0,nonNominal:0}]))
  const identity=s=>JSON.stringify([s.floor,s.paid,s.point])
  for(const row of results)for(const side of ['from','to']){
    const s=row.link[side],id=identity(s)
    if(endpoints.has(id)){
      const q=endpoints.get(id)
      assert.equal(q.grounded,row[side].grounded)
      assert.equal(q.directions,row[side].directions)
    }else endpoints.set(id,row[side])
    if(!row[side].roundTrip)failures.add(id)
    if(side==='from'&&row.link.targetFloors>1)multiples.add(id)
    const d=Math.abs(s.point[1]-heights[s.floor]),b=bins[s.floor]
    b.samples++
    b.maxOffsetMm=Math.max(b.maxOffsetMm,Math.round(d*1000))
    if(Object.values(heights).some(v=>Math.abs(v-s.point[1])<d))b.nearestConflict++
    if(d>.35)b.nonNominal++
  }
  const starts=exits.map(e=>probe(e))
  const kinds=Object.fromEntries(['stairs','escalator','elevator'].map(k=>
    [k,summarize(results.filter(r=>r.link.kind===k))]))
  const report={examined:links.length+excluded.length,
    excluded:hist(excluded,r=>r.reason+'_'+r.kind),
    exits:{n:starts.length,grounded:count(starts,s=>s.grounded),walk:count(starts,s=>s.roundTrip)},
    distinctEndpoints:endpoints.size,endpointsWithoutWalk:failures.size,
    multiFloorOriginPoints:multiples.size,ambiguousFrom:hist(links.filter(l=>l.targetFloors>1),l=>l.kind),
    total:summarize(results),kinds,levels:bins}
  if(engine){
    const isolated=[]
    for(const n of engine.nodes.values()){
      const p=engine.point(n)
      if(!failures.has(identity({floor:n.floor,paid:n.paid,point:p})))continue
      const touching=engine.spans.filter(s=>s.from.id===n.id||s.to.id===n.id)
      isolated.push({floor:n.floor,paid:n.paid,kind:n.kind,adjacent:hist(touching,s=>s.link.kind)})
    }
    report.unreachableByStraightProbe=isolated
    report.outdoorWalkDirections=count(engine.connections,s=>s.link.kind==='walk'&&s.link.outdoorGrade)
    assert.equal(report.examined,engine.connections.length)
  }else{
    report.raw={original:original.raw.connectors.length,interactionEscalators:original.registry.connectors.length,
       merged:original.map.connectors.length,unresolved:original.registry.unresolved.length,
       registeredIntermediateStops:count(original.raw.connectors,r=>r.intermediate_stops?.length),
       completeConnectors:original.raw.complete_connector_catalog,measured:original.raw.physical_accuracy_measured}
    assert.equal(report.examined,original.map.connectors.length)
  }
  console.log(name,report.total.links,report.total.bothGrounded,report.total.bothWalk,report.total.bothAxis)
  return report
}
const source=hashes()
const stations={}
await load(root,(name,...args)=>{stations[name]=inspect(name,...args)})
assert.deepEqual(hashes(),source)
const sum=f=>Object.values(stations).reduce((a,v)=>a+f(v),0)
const total={examined:sum(v=>v.examined),links:sum(v=>v.total.links),bothGrounded:sum(v=>v.total.bothGrounded),
  bothWalk:sum(v=>v.total.bothWalk),bothAxis:sum(v=>v.total.bothAxis),noAxis:sum(v=>v.total.noAxis),
  starts:sum(v=>v.exits.n),walkableStarts:sum(v=>v.exits.walk)}
console.log(total)
const report={synthetic:true,fieldVerified:false,deployed:false,tripCoverage:false,
  appVersionSpecific:true,source,stations,total}
writeFileSync(key('report.json'),JSON.stringify(report,null,2)+'\n')
