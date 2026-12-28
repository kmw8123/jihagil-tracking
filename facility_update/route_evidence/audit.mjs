// Evidence audit only. No generated labels or application routes go to a filter.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {extended} from '../maps/pc.mjs'
import {strictPC} from '../strict_probe.mjs'
import {distance} from '../surface.mjs'
import {validateExit} from '../consensus/landing.mjs'

export const ids = Object.freeze(['st-1017','st-1019','st-0158'])
const bank = l => l.bankId ?? l.physicalId

// Necessary condition only. Even a search ignoring fare and direction
// flags must stay on the labelled level. A connected result
// would require additional checks and is never called a valid passage.
function sameLevelPossible(grid,a,b) {
  const first = grid.nearest(a.point,.34), last = grid.nearest(b.point,.34)
  assert.ok(first >= 0 && last >= 0)
  const queue = new Int32Array(grid.data.count), seen = new Uint8Array(grid.data.count)
  queue[0] = first
  seen[first] = 1
  let n = 1
  for (let next=0;next<n;next++) {
    const i = queue[next]
    if (i === last) return true
    for (let d=0;d<4;d++) {
      const j = grid.links[4*i+d]
      if (j<0 || seen[j] || grid.floor(j)!==a.floor) continue
      seen[j]=1
      queue[n++]=j
    }
  }
  return false
}

export function directedPairs(grid,map,probe) {
  assert.ok(ids.includes(map.station) && grid.data.station===map.station && map.pinned && map.scene)
  const links=map.links.filter(l=>l.eligible && l.directionKnown && !l.simulationOnly)
  const pairs=[]
  let distinct=0, fare=0, level=0, rejected=0
  for(const a of links)for(const b of links){
    if(a.physicalId===b.physicalId || bank(a)===bank(b))continue
    distinct++
    const p=a.to, q=b.from
    if(p.paid!==q.paid){fare++; continue}
    if(p.floor!==q.floor){level++; continue}
    const rise=Math.round(Math.abs(p.point[1]-q.point[1])*1000)
    const direct=probe(p,[q.point])
    const flat=direct && direct.paid===p.paid && direct.crossings===0
    const disconnected=!sameLevelPossible(grid,p,q)
    const reason=rise>300?'height':disconnected?'separate-floor-components':null
    if(reason)rejected++
    pairs.push({a:a.id,ad:a.direction,b:b.id,bd:b.direction,floor:p.floor,
      paid:p.paid,riseMm:rise,direct:!!flat,disconnected,reason})
  }
  // An unexamined case is not a negative. Force a fresh review on map drift.
  assert.equal(rejected,pairs.length,'An additional pair requires an actual strict fare and walk test')
  return {eligible:links.length,distinct,fare,level,pairs}
}

function evidence(app,grid,id) {
  const doc=app.read('research/line1/smap',id,'decoded-geometry.json')
  const plan=app.data('line1Sheets/'+id)
  const proof=plan.plans.find(p=>p.src.includes('/kric/'))
  assert.equal(grid.data.sha,doc.source.sha256)
  assert.equal(proof.localSha256,createHash('sha256').update(readFileSync(app.path('public',proof.src))).digest('hex'))
  const checks=app.read('research/line1/official-plans/source',id+'-facilities.json').resultStinCnvInfoList
  if(id==='st-1017'){
    assert.ok(checks.some(f=>f.gubun==='EV' && f.prprStinCd==='0371' &&
      /4호기.*1F.*5번.*2F/.test(f.dtlLoc)))
    const bank=grid.data.gates[2]
    assert.equal(bank.body,27)
    assert.equal(bank.support,29)
    assert.equal(bank.floor,'1F')
    const mesh=n=>doc.primitives.find(p=>p.id===n)
    assert.equal(mesh(27).materialName,'SBgate01')
    assert.ok([20,27,29,30,37].every(i=>mesh(i).nodeName==='1F'))
    const lift=grid.data.routes['exp-5-3-elevator'].entryLift
    assert.equal(lift.id,'0371-4')
    assert.ok(distance(lift.upperDoor,lift.lowerDoor)<.2)
    return {axisAligned:true,labelSource:'KRIC-0371-EV4',mesh:'27,29,30,37'}
  }
  if(id==='st-1019'){
    const a=app.read('research/line1/physical/north/anchors.json')[id]
    assert.equal(grid.data.sha,a.sha256)
    assert.equal(a.stairs.length,grid.data.stairs.length)
    for(const [i,s] of a.stairs.entries()) {
      const r=grid.data.stairs[i]
      assert.equal(s.primitive,27)
      assert.ok(distance(s.a,r.a)<.00001 && distance(s.b,r.b)<.00001)
      assert.equal(s.a[1],r.a[1])
      assert.equal(s.b[1],r.b[1])
    }
    assert.ok(a.stairs[0].entries.includes('3') && a.stairs[1].entries.includes('3'))
    assert.equal(a.stairs[0].b[1],a.stairs[1].a[1])
    return {sections:a.stairs.map(s=>s.points.length),firstTwoShareHeight:true}
  }
  assert.ok(checks.some(f=>f.gubun==='EV' && /2번출구/.test(f.dtlLoc)))
  const records=plan.routes.filter(t=>t.type==='exit' && /2번/.test(t.from))
  assert.ok(records.length>=2 && records.every(r=>r.steps.some(t=>/내부 엘리베이터/.test(t))))
  return {twoLiftPlans:records.length,cataloguedFlights:grid.data.stairs.length}
}

// Independent movement check of an existing app itinerary. It has access to
// route labels and therefore may only diagnose a missing inventory record.
async function physical(app,grid,id){
  const {StationNavigator}=await app.load('domain/physicalWalk')
  const key={'st-1017':'exp-5-3-elevator','st-1019':'link-3-1020','st-0158':'exp-158-2-775'}[id]
  const r=grid.data.routes[key]
  assert.ok(r && !r.reason)
  const nav=new StationNavigator(grid,r)
  let w=nav.begin,rideCount=0,rideTicks=0,steps=0,gateCount=0,changedWithoutRise=0,levelSteps=0
  const walk=[w],layers=[grid.floor(w.i)], rideFrames=[]
  let gate=-1,board=-1,land=-1
  const path=nav.routeFrom(w,30000)
  for(const i of path.slice(1)){
    const prev=w, lift=nav.activeLift(w)
    if(lift && lift.upper===w.i && lift.lower===i){
      board=walk.length-1
      w=nav.board(w)
      assert.ok(w.ride)
      while(w.ride){
        const p=w.point
        w=nav.rideTick(w,1/30)
        rideFrames.push(w.point.slice())
        assert.ok(Math.hypot(...p.map((x,k)=>x-w.point[k]))<.42)
        assert.ok(++rideTicks<2000)
      }
      assert.equal(w.paid,prev.paid)
      rideCount++
      land=walk.length
    }else{
      const p=grid.xyz(i), d=distance(p,w.point)
      assert.ok(d<=.16)
      w=nav.advance(w,p[0]-w.point[0],p[2]-w.point[2],d)
      steps++
      if(w.paid!==prev.paid){
        assert.equal(w.paid,nav.bank)
        gateCount++
        gate=walk.length
      }
      if(grid.floor(w.i)!==grid.floor(prev.i)){
        levelSteps++
        if(Math.abs(w.point[1]-prev.point[1])<.001) changedWithoutRise++
      }
    }
    assert.equal(w.i,i)
    assert.ok(!w.transferred)
    walk.push(w)
    if(grid.floor(i)!==layers.at(-1))layers.push(grid.floor(i))
  }
  assert.equal(gateCount,1)
  assert.ok(w.arrived && w.i===nav.goal)
  const report={steps,gateCount,rideCount,rideTicks,bank:nav.bank,levelSteps,changedWithoutRise,layers}
  return {report,walk,gate,board,land,rideFrames}
}

export async function auditStation(app,grid,map,inspect) {
  const probe=strictPC(app,grid,map)
  const summary=directedPairs(grid,map,probe)
  const proof=evidence(app,grid,map.station)
  const {report,walk,gate,board,land,rideFrames}=await physical(app,grid,map.station)
  if(map.station==='st-1017'){
    assert.ok(board>=0 && land>board && gate>land && report.bank===2)
    const lift=map.links.find(l=>l.kind==='elevator'&&l.eligible)
    assert.ok(validateExit(probe,lift,[]))
    assert.ok(distance(walk[land].point,lift.to.point)<.001)
    const after=walk.slice(land)
    report.heightSpreadMm=Math.round(1000*(Math.max(...after.map(w=>w.point[1]))-Math.min(...after.map(w=>w.point[1]))))
    const seam=after.findIndex(w=>grid.floor(w.i)!==lift.to.floor)
    report.seamOffset=seam+land-gate
    report.originalLandingToGate=!!probe(lift.to,after.slice(1,gate-land+2).map(w=>w.point))
    report.beforeSeam=probe(lift.to,after.slice(1,seam).map(w=>w.point))?.crossings===0
    report.gateLabels=[grid.floor(walk[gate-1].i),grid.floor(walk[gate].i)]
  }
  if(map.station==='st-1019'){
    const s=grid.data.stairs[2]
    report.descentEnds=[s.b,s.a].map(p=>walk.findIndex(w=>w.i===grid.nearest(p)))
    const [top,bottom]=report.descentEnds
    assert.ok(top>gate && bottom>top)
    const before=walk.slice(gate,top).findLastIndex(w=>grid.floor(w.i)==='2F')+gate
    assert.ok(before>=gate)
    report.lastUpperToTreadMm=Math.round((walk[before].point[1]-walk[top].point[1])*1000)
    report.lastUpperToTreadSteps=top-before
    report.gateStep=gate
  }
  const plane=walk[gate].point[1], last=walk.at(-1).point[1]
  report.paidHeightMm=Math.round((last-plane)*1000)
  report.paidHeightSteps=walk.slice(gate+1).filter((w,k)=>Math.abs(w.point[1]-walk[gate+k].point[1])>.01).length
  if(inspect)await inspect({grid,map,probe,walk,rideFrames,land,gate,board})
  return {id:map.station,...summary,proof,report}
}

export async function audit(root,inspect){
  const result=[]
  for(const id of ids)for await(const map of extended(root,id,async (app,grid,m)=>{
    result.push(await auditStation(app,grid,m,inspect))
  }))assert.equal(map.station,id)
  assert.equal(result.length,ids.length)
  return result
}
