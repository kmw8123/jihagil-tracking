// Verify the local files without exporting per-entrance data or replacing old captures.
import assert from 'node:assert/strict'
import {readFileSync, writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {hash, json, source} from '../station_system/source.mjs'
import {tally} from '../route_refresh/rolling.mjs'

const research = f => resolve(import.meta.dirname, f)
const station = 'st-1019'
const root = resolve(process.argv[2])
const bundle = f => resolve(root, 'artifacts/line1/dec25', f)
const read = f => json(bundle(f))
const digest = f => hash(readFileSync(f))
const stamp = f => hash(readFileSync(f, 'utf8').replaceAll('\r\n', '\n'))
const model = read('pc-gates/manifest.json')
const original = read('pc-check/manifest.json')
const served = read('pc-gates/verified.json')
const screen = read('pc-gates/screens.json')
const evidence = read('connector-check/fare.json')
const plan = read('connector-check/geometry.json')
const body = read('connector-check/body.json')
const ramp = read('connector-check/ramp.json')
const baseRows = json(research('../sample_recovery/edges.json'))
const ledger = json(research('../stepfree_audit/rows.json'))
const appFile = f => resolve(root,'public/line1-physical',station,f)
const load = f => import(pathToFileURL(f))
const {numberedOrigin} = await load(resolve(root,'scripts/numbered-origin.mjs'))
// The preview server also validates all 284 client files and the four map digests.
const preview = await load(bundle('pc-gates/local.mjs'))
const {StationNavigator, StationSurface} = await load(bundle('pc-check/final.ts'))
assert.equal(preview.root, root)
assert.deepEqual(model.stages, {...original.stages,[station]:['connector-check/fare',
  'd9f4b0d2f0a3621880078b3122002492badcf6a4733a1cbe484bffb9b49ceef8']})
assert.equal(served.engine, model.files['final.ts'])
assert.equal(served.renderer, model.client.digest)
assert.equal(model.kwWalk,evidence.candidate)
assert.equal(model.files['final.ts'],evidence.pc)
assert.equal(stamp(resolve(root,'src/domain/physicalWalk.ts')),baseRows.engine)
assert.equal(plan.source.model,digest(resolve(root,'research/line1/smap',station,'source.glb')))
assert.deepEqual(evidence.inputs,plan.source)
assert(evidence.geometryUnchanged)
for(const [key,filename] of Object.entries({walk:'walk.json',grid:'surface.bin',scene:'scene.bin'})){
  assert.equal(digest(appFile(filename)),plan.source[key])
  assert.equal(digest(bundle('connector-check/original/'+station+'/'+filename)),plan.source[key])
}

const summary={source:{},preview:{},menus:{},gates:{},scope:{}}
for(const f of ['audit.mjs','final.mjs','final-0.json','final-1.json','../route_refresh/final.mjs',
  '../route_refresh/final-0.json','../route_refresh/final-1.json','../route_refresh/rolling.mjs',
  '../route_refresh/phase.mjs','../sample_recovery/edges.json','../stepfree_audit/rows.json'])
  summary.source[f]=stamp(research(f))
for(const f of ['pc-gates/manifest.json','pc-gates/local.mjs','pc-gates/verify.mjs','pc-gates/screens.mjs',
  'connector-check/geometry.py','connector-check/fare.mjs','connector-check/body.mjs','connector-check/ramp.mjs'])
  summary.preview[f]=digest(bundle(f))
summary.preview.engine=model.files['final.ts']
summary.preview.client=model.client.digest
summary.preview.clientFiles=model.client.count
summary.preview.original=plan.source.walk
summary.preview.candidate=model.kwWalk

function count(object,key,n=1){object[key]=(object[key]??0)+n}
const at = (label,values) => {
  const byId = new Map(values.map(row=>[row[label],row]))
  assert.equal(values.length,byId.size)
  return byId
}

function verifyStation(data,rows){
  const before=json(appFile('walk.json'))
  assert.equal(data.gates.length,2)
  const expected=structuredClone(before)
  for(const aperture of plan.openings){
    const gate=expected.gates[aperture.bank]
    assert.equal(gate.wideGatePrimitive,aperture.primitive)
    gate.readerGaps=[[-gate.width/2,gate.width/2],aperture.side]
  }
  assert.deepEqual(data,expected)
  const bytes=readFileSync(appFile('surface.bin'))
  const surface=doc=>new StationSurface(doc,bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength))
  const s0=surface(before),s1=surface(data)
  for(const field of ['cells','links','fare'])assert.deepEqual(s0[field],s1[field])
  for(const [bank,g] of data.gates.entries()){
    const [x,z]=g.normal,dir=x?0:2
    const stats={edges:0,cases:0,oldErrors:0,newErrors:0}
    for(let i=0;i<data.count;i++){
      const j=s1.links[4*i+dir]
      if(j<0||!s1.fare[4*i+dir]||Math.abs(s1.xyz(i)[1]-g.lane[1])>.32)continue
      stats.edges++
      for(const sign of [1,-1])for(const offset of [-.074,0,.074]){
        stats.cases++
        const start=sign>0?j:i,end=sign>0?i:j
        for(const s of [s0,s1]){
          const point=s.xyz(start)
          point[0]+=z*offset
          point[2]-=x*offset
          const w=s.walk({i:start,point,paid:sign>0?-1:bank,arrived:false},x*sign,z*sign,s.pitch)
          assert.equal(w.i,end)
          if(w.paid!==(sign>0?bank:-1))count(stats,s===s0?'oldErrors':'newErrors')
        }
      }
    }
    const test=served.gates[bank]
    assert.deepEqual(stats,{edges:test.edges,cases:test.cases,oldErrors:test.missesBefore,newErrors:test.missesAfter})
    assert.equal(stats.newErrors,0)
    summary.gates[g.floor]=stats
  }
  const motion=at('id',screen.stats),pc=at('id',served.rows),records=at('key',evidence.result)
  assert.equal(screen.hidden,true)
  assert.deepEqual(screen.errors,[])
  for(const index of [motion,pc,records])assert.equal(index.size,rows.length)
  assert.equal(rows.length,15)
  for(const row of rows){
    const id=row.id,v=pc.get(id),old=records.get(id),action=motion.get(id)
    assert.equal(row.mode,'normal')
    assert.equal(action.walk,model.kwWalk)
    assert.equal(action.begin.route,id)
    assert.equal(action.after.route,id)
    assert.equal(action.begin.model,'ready')
    assert.equal(action.after.model,'ready')
    assert.notEqual(action.after.cell,action.begin.cell)
    assert(Math.hypot(action.after.x-action.begin.x,action.after.z-action.begin.z)>.1)
    const nav=new StationNavigator(s1,data.routes[id])
    const oldNav=new StationNavigator(s0,before.routes[id])
    const path=nav.routeFrom(nav.begin,30000)
    assert.deepEqual(path,oldNav.routeFrom(oldNav.begin,30000))
    assert.equal(hash(JSON.stringify(path)),old.hash)
    assert.equal(v.pathHash,old.hash)
    assert.equal(nav.bank,old.bank)
    assert.equal(old.bypass,false)
    assert.equal(old.detour,true)
    assert.equal(nav.destination[nav.begin.i],-1)
    assert(nav.surface.field(nav.after,false,-Infinity,Infinity,false,true)[nav.before]<0)
    assert(!nav.advance({...nav.begin,i:nav.goal,point:s1.xyz(nav.goal)},0,0,0).arrived)
    for(const type of ['direct','detour','rolling']){
      const trip=v[type]
      assert.equal(trip.paidChanges,1)
      assert.equal(trip.gate,nav.bank)
      assert.equal(trip.off,type==='detour')
    }
    assert(v.planMs>=0&&v.planMs<5000&&v.detour.replanMs>=0&&v.detour.replanMs<5000)
    // First arrival includes the app's tolerance. Keep walking to the exact target too.
    let w=nav.begin,arrival=0,paid=0,steps=0
    while(!w.arrived||w.i!==nav.goal){
      assert(++steps<30000)
      const i=nav.routeFrom(w,240)[1],p=s1.xyz(i)
      const next=nav.advance(w,p[0]-w.point[0],p[2]-w.point[2],s1.pitch)
      assert.equal(next.i,i)
      if(next.paid!==w.paid)paid++
      if(!arrival&&next.arrived)arrival=steps
      w=next
    }
    assert.equal(paid,1)
    assert.equal(w.paid,nav.bank)
    assert.equal(arrival,row.steps)
    assert.equal(arrival,old.rolling)
    assert.equal(steps,v.rolling.steps)
    assert.equal(steps-arrival,5)
    count(summary.scope,'arrivalSteps',arrival)
    count(summary.scope,'targetSteps',steps)
  }
  assert.equal(summary.scope.targetSteps,served.summary.rollingSteps)
  summary.scope.keyboard=motion.size
  summary.scope.gateMenus=rows.length
  for(const test of body){
    assert(!test.issues.length&&test.otherPassed===0&&test.posts.every(entry=>entry.blocked))
    count(summary.scope,'gateSamples',test.count-test.noStart)
    count(summary.scope,'bodyBlocks',test.other)
    count(summary.scope,'posts',test.posts.length)
  }
  assert.equal(ramp.registered,false)
  assert.deepEqual(ramp.source,plan.source)
  for(const e of ramp.rows){
    assert(pc.has(e.key)&&e.route.paid===1&&e.closed&&e.recover.off&&e.segmentedReplay)
    assert.equal(e.guarded.unverifiedSlope,0)
  }
  summary.scope.rampResearchOnly=ramp.rows.length
}

const all=[],seen=new Set()
const app=await source(root)
let stop
try{
  stop=await preview.serve()
  const ids=app.locations.filter(x=>x.key.startsWith('l1-')).map(x=>x.id)
  assert.equal(ids.length,102)
  assert.deepEqual(Object.keys(served.requests).sort(),[...ids].sort())
  for(const batch of [0,1]){
    const prev=json(research('../route_refresh/final-'+batch+'.json'))
    const now=json(research('final-'+batch+'.json'))
    assert.deepEqual(now.stations,prev.stations)
    assert.deepEqual(Object.keys(now.stations),ids.filter((_,i)=>i%2===batch))
    assert.deepEqual(now.total,prev.total)
    assert.equal(now.engine,summary.preview.engine)
    assert.equal(now.package,model.files['manifest.json'])
    assert.equal(now.check,summary.source['final.mjs'])
    assert.equal(prev.check,summary.source['../route_refresh/final.mjs'])
    assert.equal(now.changed,model.stages[station][1])
    const part=[]
    for(const [id,counts] of Object.entries(now.stations)){
      assert(!seen.has(id));seen.add(id)
      const overlay=model.stages[id]
      const pub=resolve(root,'public/line1-physical',id)
      const prefix=overlay?bundle(overlay[0]+'/'+id):pub
      const files=['walk.json','scene.bin','surface.bin']
      const originalHash=hash(files.map(f=>digest(resolve(pub,f))).join('/'))
      const hashes=files.map(f=>digest(resolve(prefix,f)))
      const activeHash=hash(hashes.join('/'))
      assert.equal(originalHash,baseRows.rows.find(r=>r.id===id).digest)
      assert.equal(activeHash,overlay?overlay[1]:originalHash)
      const originalRun=read('rolling-01/'+id+'.json')
      const previous=read('pc-check/final-'+id+'.json')
      const entry=read('gate-repeat/final-'+id+'.json')
      assert.equal(originalRun.digest,originalHash)
      assert.equal(previous.digest,id===station?originalHash:activeHash)
      assert.equal(entry.digest,activeHash)
      assert.equal(previous.engine,entry.engine)
      assert.equal(entry.engine,now.engine)
      assert.equal(entry.check,now.check)
      assert.equal(previous.check,prev.check)
      assert.deepEqual(entry.rows,previous.rows)
      assert.deepEqual(entry.rows.map(r=>[r.id,r.mode]),originalRun.rows.map(r=>[r.id,r.mode]))
      const live=(await app.loadWalkRoutes(id)).filter(r=>r.boarding)
      assert.deepEqual(live.map(r=>[r.id,r.boarding.mode]),entry.rows.map(r=>[r.id,r.mode]))
      assert.equal(at('id',entry.rows).size,counts.menus)
      for(const f of files.slice(0,overlay?3:1)){
        const result=await fetch(new URL('/line1-physical/'+id+'/'+f,preview.origin))
        assert.equal(result.status,200)
        const b=hash(Buffer.from(await result.arrayBuffer()))
        assert.equal(b,hashes[files.indexOf(f)])
        assert.equal(b,served.requests[id][f])
        count(summary.preview,'requests')
      }
      const data=json(resolve(prefix,'walk.json'))
      assert.equal(data.station,id)
      if(id===station)verifyStation(data,entry.rows)
      for(const r of entry.rows){
        assert(r.checked&&r.state==='arrived'&&r.paid===1&&r.backtrack===0&&r.steps>0)
        assert(r.mode==='normal'||r.mode==='elevator')
        if(r.mode==='normal')assert.equal(r.rides,0)
        assert.equal(r.rides===0,r.frames===0)
        const q=data.routes[r.id]
        const numbered=numberedOrigin({exit:String(q.number),startLabel:q.startLabel})
        const scope=summary.menus[r.mode]??={}
        count(scope,numbered?'numbered':'separate')
        if(!r.rides)count(scope,'noRide')
        if(r.mode==='elevator'&&!r.rides)assert(numbered)
      }
      assert.deepEqual({...tally(entry.rows),dual:entry.rows.length,backtracks:0,
        stepsChanged:entry.rows.filter((r,i)=>r.steps!==originalRun.rows[i].steps).length},counts)
      part.push(...entry.rows)
    }
    assert.deepEqual(tally(part),now.total)
    all.push(...part)
  }
}finally{
  if(stop)stop()
  await app.close()
}
summary.stations=seen.size
summary.total=tally(all)
summary.scope.fieldTested=false
summary.ledger={reviewed:ledger.length,fixed:ledger.filter(r=>r.reason==='fixed').length,
  pending:ledger.filter(r=>r.reason!=='fixed').length,kwPending:ledger.filter(r=>r.station===station&&r.reason!=='fixed').length}
assert.equal(summary.ledger.pending,422)
assert.equal(summary.total.menus,3658)
const output=research('audit.json')
if(process.argv.includes('--record'))writeFileSync(output,JSON.stringify(summary,null,2)+'\n',{flag:'wx'})
else assert.deepEqual(json(output),summary)
console.log(summary.total,summary.menus,summary.scope,summary.ledger)
