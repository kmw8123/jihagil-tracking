// Aggregate station links in process without writing any local coordinates.
import {resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {mobile} from './mobile.mjs'
import {extended} from './pc.mjs'
import {levelCode} from '../../station_system/tracking.mjs'
const root=resolve(process.argv[2]??fileURLToPath(new URL('../../../station-guide/',import.meta.url)))
const current=JSON.parse(readFileSync(new URL('../../mobile_links/report.json',import.meta.url)))
const stationIds=JSON.parse(readFileSync(new URL('../../station_system/stations.json',import.meta.url)))
function count(){
  return {stations:0,withEligible:0,gate:{n:0,eligible:0},stairs:{n:0,eligible:0},
    elevator:{n:0,eligible:0},escalator:{n:0,eligible:0},holds:{},excluded:{},
    boundaries:{},ineligibleEscalatorRecordsWithoutDirection:0}
}
function add(obj,k,n=1){obj[k]=(obj[k]??0)+n}
function audit(row,summary){
  summary.stations++
  if(row.links.some(l=>l.eligible))summary.withEligible++
  for(const e of row.excluded)add(summary.excluded,e.reason,e.records??1)
  for(const e of row.boundaries??[])add(summary.boundaries,e.kind)
  for(const l of row.links){
    summary[l.kind].n++
    assert.equal(l.fieldVerified,false)
    assert.equal(l.operationVerified,false)
    assert.equal(l.routeEligible,false)
    if(l.kind==='escalator'&&!l.directionKnown){
      summary.ineligibleEscalatorRecordsWithoutDirection++
      assert.equal(l.eligible,false)
    }
    if(!l.eligible){
      for(const hold of l.why.split('|'))add(summary.holds,hold)
      continue
    }
    summary[l.kind].eligible++
    assert(l.directionKnown&&!l.simulationOnly&&l.provenance!=='inferred')
    if(l.kind==='gate'){
      assert.equal(l.crossingProbe,true)
      assert.notEqual(l.from.paid,l.to.paid)
      assert.equal(l.from.floor,l.to.floor)
    }else{
      assert((levelCode(l.to.floor)-levelCode(l.from.floor))*(l.to.point[1]-l.from.point[1])>0)
      assert.equal(l.from.paid,l.to.paid)
      if(l.fromSupport)assert(l.fromSupport.roundTrip&&l.toSupport.roundTrip)
      if(l.straightProbe!=null)assert(l.straightProbe)
    }
  }
}
const report={schema:'local-facilities-1',measuredField:false,routeAuthorization:false,
  primary:{},pc:count(),pcChangedDigests:0,pcSceneConflicts:0}
const processed=[]
for(const row of await mobile(root)){
  const stats=report.primary[row.station]=count()
  audit(row,stats)
  const vertical=row.links.filter(x=>x.kind!=='gate')
  assert.equal(vertical.length,current.stations[row.key].total.links)
  assert.equal(vertical.filter(x=>x.fromSupport.roundTrip&&x.toSupport.roundTrip).length,
    current.stations[row.key].total.bothWalk)
  if(row.key==='gangnam'){
    const gates=row.links.filter(l=>l.kind==='gate')
    assert.equal(new Set(gates.map(g=>g.bankId)).size,11)
    assert.equal(gates.length,72)
    assert.equal(row.links.filter(l=>l.observationOnly).length,4)
  }
  processed.push(row.station)
}
for await(const row of extended(root)){
  if(!row.pinned)report.pcChangedDigests++
  if(!row.scene)report.pcSceneConflicts++
  audit(row,report.pc)
  processed.push(row.station)
}
assert.deepEqual(processed.sort(),stationIds.sort())
assert.equal(new Set(processed).size,105)
assert.equal(report.pc.stations,102)
process.stdout.write(JSON.stringify(report,null,2)+'\n')
