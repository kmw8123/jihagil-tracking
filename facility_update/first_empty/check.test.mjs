import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {walkReason,diagnose} from './explain.mjs'
import {stream} from '../terrain/measure.mjs'
import {prior} from '../floor_bank/experiment.mjs'

const w={point:[0,0,0],i:0,paid:-1}
const grid={pitch:.15,xyz:()=>[0,0,0],level:()=> '1F',nearest:()=>0,walk:p=>p}
const v={dx:.15,dz:0,d:.15}
test('the first invalid grid substep is classified without relaxing motion checks',()=>{
  assert.equal(walkReason(grid,w,v).why,'grid.stopped')
  const testWith=(x,y)=>walkReason({...grid,walk:()=>({...w,point:[x,y,0]})},w,v)
  assert.equal(testWith(.1,0).why,'grid.partial')
  assert.equal(testWith(.15,.31).why,'grid.verticalGap')
  assert.equal(testWith(.15,.1).w.point[0],.15)
  assert.equal(walkReason({...grid,manualRun:[1]},w,v).why,'grid.manual')
})

test('no intervention in terrain outputs on all-beam death',()=>{
  const origin={point:[0,0,0],floor:'1F',paid:false}
  for(const [d,p,expected] of [[.6,1000,'grid'],[0,999.9,'height']]){
    const observations=[{ms:0,delta:[0,0],pressure:1000},{ms:500,delta:[d,0],pressure:p},
      {ms:1000,delta:[0,0],pressure:1000}]
    const row={map:{pinned:true,scene:true,links:[]},origin,grid,probe:()=>null,
      truth:[origin,origin,origin],observations,events:[{sample:2,kind:'gate'}]}
    const observed=diagnose(row,observations,prior)
    assert.equal(observed.death.bins.all,expected)
    assert.equal(observed.first,1)
    assert.equal(observed.zero,2)
    assert.deepEqual(observed.path,stream(row).path)
  }
})

test('all initial losses partition the fixed reference, with one count per parent',()=>{
  const r=JSON.parse(readFileSync(new URL('result.json',import.meta.url)))
  const total=h=>Object.values(h).reduce((a,b)=>a+b,0)
  assert.equal(total(r.cross),194)
  assert.ok(r.baselineMatched)
  for(const [k,n] of Object.entries({clean:11,drift:191,clean_normal:4,clean_elevator:7,
    drift_normal:97,drift_elevator:94})){
    const a=r.causes[k]
    for(const key of ['all','best','width','fare','lift','gateRange','context','contextCause'])
      assert.equal(total(a[key]),n)
    assert.equal(total(a.byParent),Object.entries(a.width).reduce((sum,[width,count])=>sum+width*count,0))
    assert.equal(a.metrics.timeSeconds.n,n)
    assert.ok(total(a.mvs)>=total(a.byParent))
  }
})
