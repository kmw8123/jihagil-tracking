import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {JointGrid} from '../grid_mobile/grid.mjs'
import {SurveyFloor,GridHistory} from './history.mjs'

const dx=2**20
const bank=[0,0,1,1,1.5,0,2,1,3,0,3,0]
function survey(){
  return {
    bank,mag:[0,0,0,1,1,1,2,2,2],
    wifi:[1,0,0,1,0,0],ble:[1,0,0],
    stencil:[0,0,1,dx,1,1,2*dx,2,1,-dx,0,.5,3*dx,2,.75]
  }
}
const floor=new SurveyFloor(survey())
function q(i,extras={}){
  return {tick:i*2,start:0,floor,u:[0,0],arc:0,mag:[0,0,0],ok:1,
          wifi:[1,0],ble:[1],...extras}
}

test('current similarities, isolated radio, missing magnetic and no support',()=>{
  const hist=new GridHistory()
  const {aux,mats}=hist.step(q(0))
  assert.deepEqual(aux,[1,1,0,1,1])
  assert.equal(mats[6][0],Math.fround(1.102))
  assert.equal(mats[6][2],0)
  assert.deepEqual([...mats[7]],[4.5,-3,-3])
  const silent={ok:0,wifi:[0,0],ble:[0]}
  assert.deepEqual(hist.step(q(1,silent)).aux,[2,1,0,1,0])
  const isolated=hist.step(q(2,{...silent,start:2}))
  assert.deepEqual(isolated.aux,[1,0,0,0,0])
  assert.ok(isolated.mats.every(a=>a.every(v=>v===0)))
})

test('a 12-second history with separate recent four and older scores',()=>{
  const hist=new GridHistory()
  for(let i=0;i<=15;i++){
    const {aux,mats}=hist.step(q(i,{ok:0}))
    const n=Math.min(13,i+1)
    assert.deepEqual(aux,[n,n,0,n,1])
    assert.equal(mats[4][0],4.5*Math.min(n,4))
    assert.equal(mats[5][0],4.5*Math.max(0,n-4))
    assert.equal(mats[3][0],n)
  }
})

test('20 m retained, greater distances discarded; half-cell offsets round to even',()=>{
  const hist=new GridHistory()
  hist.step(q(0))
  const s=hist.step(q(1,{u:[.75,0],arc:20}))
  assert.equal(s.aux[0],2)
  assert.equal(s.mats[3][0],2)
  const t=hist.step(q(2,{u:[3,0],arc:22.25}))
  assert.deepEqual(t.aux,[2,2,2.25,2,1])
  // Backward shift -1.5 cells rounds to -2. The first prior cell is absent.
  assert.deepEqual([...t.mats[3]],[1,1.5,2])
})

test('between-second floor change, missing atlas and chronological input',()=>{
  const hist=new GridHistory()
  hist.step(q(0))
  assert.deepEqual(hist.step(q(1,{start:1})).aux,[1,1,0,1,1])
  assert.equal(hist.step(q(2,{start:2,floor:null})),null)
  assert.equal(hist.step(q(3,{start:3})).aux[0],1)
  assert.throws(()=>hist.step(q(3,{start:3})),RangeError)
  assert.throws(()=>hist.step(q(4,{start:3,arc:NaN})),RangeError)
  assert.throws(()=>hist.step(q(4,{start:3,wifi:[0]})),RangeError)
  assert.throws(()=>hist.step(q(4,{start:2})),RangeError)
  assert.equal(hist.step(q(4,{start:3})).aux[0],2)
})

test('reused survey and observation buffers cannot change previous evidence',()=>{
  const src=survey()
  const active=new SurveyFloor(src)
  src.wifi.fill(0)
  const hist=new GridHistory()
  const first=q(0,{floor:active})
  const r=hist.step(first)
  r.mats[7].fill(-50)
  first.wifi.fill(0)
  const next=hist.step(q(1,{floor:active,ok:0,wifi:[0,0],ble:[0]}))
  assert.equal(next.mats[4][0],Math.fround(Math.fround(1.102)+4.5))
})

test('matrix outputs feed the portable scoring model',()=>{
  const net=new JointGrid(JSON.parse(readFileSync(new URL('../grid_mobile/joint.json',import.meta.url),'utf8')))
  const {mats,aux}=new GridHistory().step(q(0))
  const grid=net.rank(0,bank,mats,aux)
  assert.equal(grid.candidates.length,2)
  assert.ok(grid.candidates.every(a=>a.every(Number.isFinite)))
})
