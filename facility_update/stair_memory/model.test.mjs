import test from 'node:test'
import assert from 'node:assert/strict'
import {sequence} from './model.mjs'
import {read} from '../terrain/measure.mjs'

const make=i=>({before:{beam:[{level:'1F',w:{paid:-1}}],clock:500*i-500,events:0},
  s:{ms:i*500,pressure:1000},raw:{pending:false,floor:'1F',paid:false}})
test('One current observation can retrieve only the contiguous previous 3 seconds',()=>{
  const saved=Array.from({length:15},(_,i)=>make(i))
  const seq=sequence(saved,[make(15)],0)
  assert.deepEqual(seq.map(r=>r.length),[3,4,5,6])
  assert.equal(seq[0].at(-1).s.ms,7500)
  assert.equal(seq.at(-1)[0].s.ms,5000)
  assert.equal(sequence([],[],0).length,0)
  assert.equal(sequence(saved,saved.slice(-6),0).length,0)
})
test('Lost time, invalid height, announced gate, and previously shown zone cannot be revised',()=>{
  const saved=[make(1),make(2),make(3)]
  for(const mod of [{raw:{event:true}},{s:{ms:1500,pressure:NaN}},{raw:{paid:true,floor:'1F'}},
    {raw:{paid:false,floor:'2F'}},{s:{ms:1499,pressure:1000}},{before:{clock:1000,events:1}}]){
    assert.deepEqual(sequence([...saved.slice(0,-1),{...saved[2],...mod}],[make(4)],0),[])
  }
  assert.deepEqual(sequence(saved,[make(4)],1),[])
})
test('Same 32 forward comparisons preserve every observation and all failed reversals',()=>{
  const seeds=new Set()
  for(const name of ['summary','fresh']){
    const a=read('../stair_memory/'+name+'.json')
    const b=read('../stair_recovery/'+name+'.json')
    assert.equal(a.fieldVerified,false)
    assert.equal(a.fresh,name==='fresh')
    let points=0
    for(const [k,rows] of Object.entries(a.sets)){
      assert.equal(rows.length,8)
      for(const [i,x] of rows.entries()){
        seeds.add(x.seed)
        assert.deepEqual(x.projected,b.sets[k][i].projected)
        const y=x.recovered
        assert.equal(y.hit5-x.projected.hit5,x.delta.gained-x.delta.lost)
        assert.equal(y.hit5+y.missed+y.absent+y.wrongFloor+y.wrongXY+y.both,y.points)
        assert.equal(y.calls,y.correct5s+y.unmatched)
        if(y.turn.unconfirmed)assert.equal(y.turn.lastHit,0)
        assert.ok(y.maxCorrection<=5)
        assert.ok(y.hit3<=y.hit5)
        points+=y.points
      }
    }
    assert.equal(points,8078)
  }
  assert.equal(seeds.size,32)
})
