import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {bridge} from './grid.mjs'
import {predict,run} from './run.mjs'

const saved=JSON.parse(readFileSync(new URL('result.json',import.meta.url)))
const origin={point:[0,0,0],floor:'1F',paid:false}
function fixture(){
  const cfg={probe(start){
    let side=start.paid
    return {point:start.point,paid:()=>side,walk(p,q){
      if(q[2]>.05)return null
      if(q[0]>.12)side='shinbundang'
      return q
    }}
  }}
  const c={stationFareZoneAt:()=> 'outside'}
  return bridge({cfg,c,inventory:{links:[]}},origin)
}
test('free motion, blocked surface, unregistered fare crossing, no destination snap',()=>{
  const {grid}=fixture()
  const w={point:origin.point,i:grid.nearest(origin.point),paid:-1}
  const ok=grid.walk(w,.1,0,.1)
  assert.deepEqual(ok.point,[.1,0,0])
  assert.equal(grid.walk(w,0,.1,.1),w)
  assert.equal(grid.walk(w,.14,0,.14),w)
  assert.equal(grid.walk(w,.4,0,.4),w)
  assert.equal(grid.nearest([10,2,3]),-1)
  assert.equal(grid.level(ok.i),'1F')
  assert.equal(grid.data,undefined)
  assert.deepEqual(grid.walk(w,.1,0,.1),ok)
})
test('no mode, intended route or future in model inputs',()=>{
  const input={...fixture(),origin,observations:Array.from({length:8},(_,i)=>({ms:i*500,delta:[0,0],pressure:1000}))}
  for(const k of ['events','goal','truth','mode','plan','counts'])Object.defineProperty(input,k,{get(){throw Error('Leak')}})
  assert.equal(predict(input).length,8)
})
test('five walked app itineraries contain continuous animations and unique entry evidence',()=>{
  let n=0
  for(const [key,modes] of Object.entries(saved.sessions))for(const [kind,s] of Object.entries(modes)){
    if(key==='gangnam'&&kind==='stairs'){
      assert.equal(s.walks,0)
      assert.ok(s.held['no-eligible-direction'])
      continue
    }
    n+=s.walks
    assert.equal(s.walks,1)
    assert.equal(s.gate,1)
    assert.ok(s.steps>0&&s.frames>30)
    assert.equal(s[kind],2)
    assert.equal(s[kind==='stairs'?'elevator':'stairs'],0)
    assert.equal(s.sections,3)
    assert.equal(s.supported,3)
    assert.equal(s.exactPaths,3)
    assert.equal(s.crossings,1)
    assert.equal(s.uniqueGates,1)
    for(const t of Object.values(saved.scores[key][kind])){
      assert.ok(t.ticks.noVerticalReference>0)
      assert.equal(t.ticks.total,['hit5','noVerticalReference','missing','far','wrongFloor']
        .reduce((a,k)=>a+(t.ticks[k]??0),0))
      assert.ok(t.correct<=t.calls&&t.correct<=t.vertical)
    }
  }
  assert.equal(n,5)
})
if(process.argv.includes('--full'))test('reproduce registered app movements and all result fields',async()=>{
  assert.deepEqual(await run(),saved)
})
