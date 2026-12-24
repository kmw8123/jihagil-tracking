import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {JointGrid,quantize} from './grid.mjs'
import {TemporalGrid} from '../temporal_input/stream.mjs'
import {TimeModel} from '../temporal_live/live.mjs'

function doc(){
  const trees=Array.from({length:100},()=>[0])
  trees[0]=[[0,2,1,2],-.125,1.25]
  return {kind:'joint',model:{bias:.5,trees}}
}
const net=new JointGrid(doc())
const bank=xs=>xs.flatMap(x=>[x,0,2,1])
const mats=s=>[s,...Array.from({length:7},()=>s.map(()=>0))]
const aux=[1,1,0,1,1]

test('equal scores keep survey order, 3m edge included in neighbours but not suppressed',()=>{
  const rows=[]
  const result=net.rank(0,bank([0,1.5,3,6,12]),mats([2,2,2,1,0]),aux,r=>rows.push(r))
  assert.deepEqual(result,{tick:0,candidates:[[0,0,.375],[3,0,.375],[6,0,.375],[12,0,.375]]})
  assert.deepEqual(Array.from(rows[0].features.slice(19)),[0,-1,3,3,0,-2,4,4,0,-102,4,5])
  assert.equal(rows.length,5)
  assert.equal(rows[4].valid,false)
  assert.equal(rows[4].raw,0)
})

test('exact half rounds to nearest even on both sides, before float32 conversion',()=>{
  for(const [x,r] of [[.00005,0],[.00015,.0001],[.00025,.0002],[-.00005,0],[-.00025,-.0002]]){
    assert.equal(quantize(x)+0,Math.fround(r))
  }
  const cells=bank([0,6])
  assert.deepEqual(net.rank(2,cells,mats([2,3]),aux).candidates,[[6,0,1],[0,0,.375]])
})

test('missing floor, unsupported observation, one-cell floor and the 8-candidate cap',()=>{
  assert.deepEqual(net.rank(2,null,null,null),{tick:2,candidates:[]})
  assert.deepEqual(net.rank(2,bank([0]),mats([3]),[1,0,0,0,0]).candidates,[])
  const xs=Array.from({length:10},(_,j)=>j*3)
  assert.equal(net.rank(0,bank(xs),mats(xs),aux).candidates.length,8)
  assert.deepEqual(net.rank(0,bank([0]),mats([1]),aux).candidates,[[0,0,.375]])
})

test('reject malformed numeric trees, missing input values and odd ticks',()=>{
  const a=doc()
  a.model.trees[0][0][2]=0
  assert.throws(()=>new JointGrid(a),RangeError)
  assert.throws(()=>net.rank(1,bank([0]),mats([0]),aux),RangeError)
  assert.throws(()=>net.rank(2,bank([0]),mats([NaN]),aux),RangeError)
  assert.throws(()=>net.predict([1]),RangeError)
  assert.throws(()=>net.rank(0,bank([0,6]),mats([2]),aux),RangeError)
})

test('released joint model runs without any survey data or external library',()=>{
  const actual=new JointGrid(JSON.parse(readFileSync(new URL('./joint.json',import.meta.url),'utf8')))
  const out=actual.rank(0,bank([0,3]),mats([0,1]),aux)
  assert.equal(out.candidates.length,2)
  assert.ok(out.candidates.every(r=>Number.isFinite(r[2]) && r[2]>=0 && r[2]<=1))
})

test('ranked candidates feed TemporalGrid directly across a floor change',()=>{
  const model=new TimeModel(JSON.parse(readFileSync(new URL('../temporal_vote/time.json',import.meta.url),'utf8')))
  const live=new TemporalGrid(model)
  const actual=new JointGrid(JSON.parse(readFileSync(new URL('./joint.json',import.meta.url),'utf8')))
  for(let tick=0;tick<24;tick++){
    const level=tick<18?1:0
    const frame={tick,base:[1,2,level],reference:level,delta:[0,.1]}
    if(tick%2===0) frame.grid=tick===12?actual.rank(tick,null):actual.rank(tick,bank([0,3]),mats([0,1]),aux)
    const {evidence,position}=live.step(frame)
    assert.ok(position.every(Number.isFinite))
    if(tick%2) assert.equal(evidence,null)
    else assert.equal(evidence.x.length,13*16*28)
  }
})
