import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {blind,stream} from './adapter.mjs'
import {predict,run,score} from './run.mjs'

const frozen=JSON.parse(readFileSync(new URL('result.json',import.meta.url)))

test('grid facade excludes goals and exposes two independently readable floor names',()=>{
  const raw={data:{station:'fake',routes:{}},pitch:.15,xyz:()=>[0,-1,2],nearest:()=>0,
    floor:()=> 'raw',walk(){}}
  const grid=blind(raw,(s,f,h,z)=>[s,f,h,z].join('/'))
  assert.equal(grid.floor(0),'raw')
  assert.equal(grid.level(0),'fake/raw/-1/2')
  assert.equal(grid.data,undefined)
  assert.equal(grid.routes,undefined)
  assert.equal(grid.goal,undefined)
  assert.ok(Object.isFrozen(grid))
})

test('two separate cabin rides preserve animation height without adding door offset to steps',()=>{
  const steps=[[0,0,0],[.15,0,0],[1,3,1],[1,3,.85],[2,6,1]]
    .map((point,i)=>({point,paid:i>=3,floor:String(point[1])}))
  const rides=new Map([[2,Array(16).fill(steps[2].point)],[4,Array(30).fill(steps[4].point)]])
  const {truth,observations,index}=stream(steps,rides)
  assert.equal(truth.filter(r=>!r).length,2)
  for(const [i,q] of observations.entries()){
    assert.deepEqual(Object.keys(q).sort(),['delta','ms','pressure'])
    assert.equal(q.ms,i*500)
  }
  for(const i of [2,4]){
    assert.deepEqual(observations[index[i]].delta,[0,0])
    assert.equal(truth[index[i]].floor,steps[i].floor)
    assert.ok(observations[index[i]].pressure<observations[index[i-1]].pressure)
  }
  assert.throws(()=>stream(steps,new Map()),/gap/)
})

test('inference only reads sensor and public map inputs, yields same prefix',()=>{
  const origin={point:[0,0,0],floor:'1F',paid:false}
  const samples=Array.from({length:16},(_,i)=>({ms:i*500,delta:[0,0],pressure:1000}))
  const row={origin,observations:samples,map:{links:[],boundaries:[]},probe:()=>null}
  for(const key of ['mode','truth','events','goal','route']){
    Object.defineProperty(row,key,{get(){throw Error('label leak')}})
  }
  const full=predict(row,false)
  row.observations=samples.slice(0,9)
  assert.deepEqual(predict(row,false),full.slice(0,9))
})

test('unknown cabin frames, unresolved states, early gates and wrong floors never get credited',()=>{
  const ref={point:[0,0,0],floor:'1F',paid:true}
  const truth=[ref,null,ref,ref],events=[{kind:'gate',sample:2,bankIndex:3}]
  const track=[{...ref,event:{kind:'gate',bankIndex:3,to:{paid:true}}},ref,
    {...ref,pending:true},{...ref,floor:'B1'}]
  const out={}
  score(out,{truth,events},track)
  assert.equal(out.ticks.total,4)
  assert.equal(out.ticks.hit5,1)
  assert.equal(out.ticks.wrongFloor,1)
  assert.equal(out.ticks.noCabinReference,1)
  assert.equal(out.ticks.missing,1)
  assert.equal(out.earlyGate,1)
  assert.equal(out.singleEntryBank,undefined)
})

test('frozen aggregate accounts for every station, mode, and tick',()=>{
  const {adapter:a,models:m}=frozen
  assert.equal(a.menu,a.scope+a.previous+a.mobile)
  assert.equal(a.stations.visited,a.scope)
  assert.equal(a.stations.one+a.stations.both,a.scope)
  assert.equal(a.normal.passedStations,99)
  assert.equal(a.elevator.passedStations,95)
  assert.equal(a.normal.rides,0)
  assert.equal(a.records.published,a.normal.records+a.elevator.records+a.records.closed)
  assert.equal(a.material.processed+a.material.missing+a.material.mismatch,a.scope)
  for(const mode of ['normal','elevator']){
    assert.equal(m.Consensus[mode].walks,a[mode].walked)
    assert.equal(m.materialConsensus[mode].ticks.total,m.heightHold[mode].ticks.total)
    for(const model of Object.values(m))for(const r of [model[mode].ticks,model[mode].final]){
      assert.equal(r.total,(r.noCabinReference??0)+(r.missing??0)+(r.wrongFloor??0)+(r.far??0)+(r.hit5??0))
      assert.ok((r.hit3??0)<=(r.hit5??0))
    }
  }
})

if(process.argv.includes('--full'))test('entire registered PC subset matches the snapshot',async()=>{
  assert.deepEqual(await run(),frozen)
})
