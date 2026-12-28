import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {review} from './merge.mjs'
import {read} from './run.mjs'
import {matrix,report} from './matrix.mjs'
const registry=read('../parallel_motion/inventory.json')
const shards=Array.from({length:6},(_,i)=>read('batch'+i+'.json'))
const output=read('summary.json')
test('six non-overlapping shards equal the measured directional coverage and pinned output',()=>{
  assert.deepEqual(review(shards,registry),output)
  assert.throws(()=>review(shards.slice(1),registry))
  assert.throws(()=>review([shards[1],...shards.slice(1)],registry))
})
test('every held input is included in both arms and each station mode',()=>{
  for(const r of Object.values(output.groups)){
    assert.equal(r.changed,r.routes)
    for(const k of ['centre','side']){
      const {before:a,after:b,diff}=r[k]
      assert.equal(a.points,b.points)
      assert.equal(a.absent,b.absent)
      assert.equal(a.hit5+diff.gained-diff.lost,b.hit5)
      for(const q of [a,b]){
        assert.ok(q.onTime<=q.rides&&q.all<=q.end5&&q.hit3<=q.hit5)
        assert.equal(q.points,q.hit5+q.absent+q.missed+q.wrongXY+q.wrongFloor+q.both)
        assert.equal(q.dropped,q.open+q.recovered)
      }
    }
  }
})
test('each physical direction counts equally in the macro report',()=>{
  const rows=matrix(shards)
  assert.equal(rows.length,46)
  assert.equal(rows.filter(t=>t.first>=16).length,19)
  assert.equal(report(rows),readFileSync(new URL('DIRECTIONS.md',import.meta.url),'utf8'))
  for(const k of ['centre','side'])for(const arm of ['before','after']){
    const values=rows.map(r=>r[k][arm])
    const corr=values.reduce((z,v)=>z+v.onTime/v.rides,0)
    assert.equal(Number((corr*100/values.length).toFixed(3)),output.all[k][arm].macro)
    assert.equal(values.reduce((z,v)=>z+v.rides,0),645)
    assert.ok(values.every(v=>v.priorLoss+v.onTime<=v.rides))
  }
})
test('no facility is promoted to an independent field trial by the simulation',()=>{
  assert.equal(output.fieldVerified,false)
  for(const k of ['centre','side']){
    const full=output.all[k].after
    assert.equal(full.total.runs,281)
    assert.equal(full.total.absent,8353)
    const known=output.strata['earlier_'+k+'_after'],newer=output.strata['extra_'+k+'_after']
    assert.equal(known.directions+newer.directions,46)
    for(const metric of ['rides','onTime','priorLoss'])assert.equal(known.total[metric]+newer.total[metric],full.total[metric])
  }
})
