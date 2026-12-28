import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import {withGangnam,metroRow} from './verify.mjs'
import {landingView} from './view.mjs'
import {audit} from './audit.mjs'

const root=process.env.STATION_GUIDE??fileURLToPath(new URL('../../station-guide',import.meta.url))
const proof=JSON.parse(readFileSync(new URL('evidence.json',import.meta.url)))
const report=JSON.parse(readFileSync(new URL('report.json',import.meta.url)))

test('only unique complete operator records establish this G/B1 floor pair',()=>{
  const data=JSON.parse(readFileSync(join(root,'research/2026-12-02/coverage-sources/seoulmetro-facilities-current.json'))).DATA
  for(const exit of [1,10]){
    const row=metroRow(data,exit)
    assert.throws(()=>metroRow([],exit))
    assert.throws(()=>metroRow([row,row],exit))
    for(const edit of [{stn_cd:'other'},{opr_sec:'B2-B1'},{elvtr_se:'ES'},
                       {elvtr_nm:'other'},{instl_pstn:'8번 출입구'}])
      assert.throws(()=>metroRow([{...row,...edit}],exit))
    assert.equal(metroRow([{...row,use_yn:null}],exit).opr_sec,'B1-1F')
  }
  assert.throws(()=>metroRow(data,8))
})

test('original geometry, doors, fares, hashes and full movement inventory are pinned',async()=>{
  await withGangnam(root,async({config,evidence})=>{
    assert.deepEqual(evidence,proof)
    const raw=config.links
    const view=await landingView(raw,evidence)
    assert.equal(view.length,96)
    assert.equal(view.filter(x=>x.observationOnly).length,4)
    assert.equal(view.filter(x=>x.kind==='stairs'&&x.simulationOnly).length,20)
    assert.equal(view.filter(x=>x.kind==='stairs'&&x.provenance==='inferred').length,2)
    for(let i=0;i<view.length;i++){
      const l=view[i],r=raw[i]
      if(!l.observationOnly){
        assert(JSON.stringify(l)===JSON.stringify(r),'unrelated record changed')
        continue
      }
      assert(/^ev-exit(1|10):G-B1:(forward|reverse)$/.test(l.id))
      assert(l.directionKnown&&!l.simulationOnly&&!l.routeEligible&&!l.fieldVerified&&!l.operationVerified)
      assert.equal(l.sourcePathProvenance,'inferred')
      assert.equal(r.provenance,'inferred')
      assert.equal(r.points.length,5)
      assert.equal(l.points.length,2)
      assert(JSON.stringify(l.points)===JSON.stringify([r.from.point,r.to.point]))
      assert.notEqual(l.from.point===r.from.point,true)
    }
    for(const mutate of [
       x=>x[0].from.point[0]+=.001,
       x=>x[0].to.paid='line2',
       x=>x[0].directionKnown=false,
       x=>x[0].simulationOnly=true,
       x=>x[0].points[2][1]+=.01,
       x=>x.pop(),
       x=>x.push(x[0])
    ]){
      const copy=structuredClone(raw)
      mutate(copy)
      await assert.rejects(landingView(copy,proof),/Changed Gangnam inventory/)
    }
    await assert.rejects(landingView(raw,{...proof,approved:[...proof.approved,'ev-exit8:G-B1:forward']}))
    await assert.rejects(landingView(raw,{...proof,routeEligible:true}))
    await assert.rejects(landingView(view,proof))
  })
})

test('strict replay, exact lift doors and control cases reproduce the aggregate report',async()=>{
  const result=await audit(root)
  assert.deepEqual(result,report)
  assert.equal(result.strict.after.arrived-result.strict.before.arrived,4)
  assert.equal(result.strict.after.wrong,0)
  assert.equal(result.bounds.additionalControlsHeld,56)
  assert.equal(result.bounds.rejectedStarts,28)
  assert(Object.values(result.doorReplay).every(([a,b])=>a===b||a==='unsupported'&&b==='arrived'))
})
