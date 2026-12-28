import assert from 'node:assert/strict'
import test from 'node:test'
import {readFileSync} from 'node:fs'
import {margin,along,nextVariance} from './uncertainty.mjs'
const read=n=>JSON.parse(readFileSync(new URL(n+'.json',import.meta.url)))
test('serial correlation adds both cross terms but cannot shrink the 1m threshold',()=>{
  const a=nextVariance(null,.5,.1)
  const b=nextVariance(a,.5,.1)
  assert.ok(Math.abs(b.variance-.005*(1+Math.exp(-.25)))<1e-10)
  assert.equal(margin({uncertainty:a}),1)
  assert.ok(margin({uncertainty:{variance:4}})>1)
})
test('heading projection never affects the distance travelled on a facility',()=>{
  for(const kind of ['stairs','gate','elevator'])assert.equal(along({kind},.5,1.1,.25),.5)
  assert.ok(along({kind:'walk'},.5,1.1,.25)<.5)
  assert.ok(along({kind:'walk'},.5,0,.25)>.5)
})
test('projection and uncertainty experiments share every route, seed, time and control',()=>{
  const fixtures=['covariance','projection','only','cap']
  const key=x=>[x.key,x.seq,x.seed,x.q.points,x.q.absent,x.changed]
  for(const end of ['', '-straight']){
    const base=read(end?'../approach_graph/other':'../approach_graph/offset')
    const neg=x=>x?.map(r=>[r.key,r.seq,r.seed,r.kind,r.unsupported])
    for(const f of fixtures){
      const d=read(f+end)
      assert.deepEqual(d.reports.map(key),base.reports.map(key))
      assert.deepEqual(neg(d.negative),neg(base.negative))
      assert.equal(d.fieldVerified,false)
      for(const {q} of d.reports){
        assert.equal(q.points,q.hit5+q.missed+q.wrongFloor+q.wrongXY+q.both+q.absent)
        assert.ok(q.hit3<=q.hit5)
      }
    }
  }
})
test('later routes are paired, actually shifted and account for all missing frames',()=>{
  const d=read('next')
  assert.equal(d.fieldVerified,false)
  for(const r of Object.values(d.coverage)){
    assert.equal(r.raw,r.duplicates+r.selected+r.skipped)
    assert.equal(r.skipped,8)
    assert.equal(r.selected,4)
    assert.equal(r.unchanged+r.missingControl+r.gateAmbiguity,0)
    assert.equal(r.changes,8)
  }
  assert.equal(d.distinctApproaches,6)
  for(const r of Object.values(d.paired)){
    assert.equal(r.original.points,r.capped.points)
    assert.equal(r.original.points,r.sameHit+r.neither+r.gained+r.lost)
    assert.equal(r.original.hit5+r.gained-r.lost,r.capped.hit5)
    for(const z of [r.original,r.capped])assert.equal(z.points,z.hit5+z.missed+z.wrongFloor+z.wrongXY+z.both+z.absent)
  }
})
