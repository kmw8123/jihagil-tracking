import test from 'node:test'
import assert from 'node:assert/strict'
import {load} from '../gate_timing/audit.mjs'
import {pin} from './loss.mjs'

const rows=[]
const code=pin()
for(let i=0;i<6;i++){
  const expected=load('../pressure_walk/part'+i+'.json').groups.noisy
  const part=i===0?null:load('../pressure_walk/loss'+i+'.json')
  test('every net loss belongs to its original partition '+i,()=>{
    if(i){
      assert.deepEqual(part.code,code)
      assert.equal(part.i,i)
      assert.ok(part.synthetic&&!part.fieldVerified)
    }
    const cases=part?.cases??[]
    for(const z of cases){
      assert.ok(expected[z.key])
      assert.equal(z.index%6,i)
      assert.ok(z.index>=0&&z.index<281)
      assert.ok(z.seq>=0&&Number.isInteger(z.seq))
      assert.equal(z.lost,Object.values(z.failures).reduce((a,b)=>a+b,0))
      assert.equal(z.lost-z.gained,z.raw.hit-z.slow.hit)
      assert.ok(z.lost>z.gained&&z.halfTicksSinceUpdate>=1)
    }
    for(const [k,v] of Object.entries(expected)){
      assert.equal(cases.filter(z=>z.key===k).length,v.slow.change.worse)
    }
  })
  rows.push(...part?.cases??[])
}
test('retain distinct simulated walks including their loss categories and full-route scores',()=>{
  assert.equal(new Set(rows.map(x=>x.index)).size,16)
  assert.equal(new Set(rows.map(x=>x.key+'/'+x.seq)).size,16)
  const sums={}
  for(const z of rows)for(const [name,n] of Object.entries(z.failures))sums[name]=(sums[name]??0)+n
  assert.deepEqual(sums,{missing:1730})
  assert.equal(rows.filter(z=>z.phase==='beforeRide').length,15)
  assert.equal(rows.filter(z=>z.phase==='justLanded').length,1)
  assert.equal(rows.filter(z=>z.halfTicksSinceUpdate<=5).length,11)
  assert.deepEqual(rows.map(z=>z.index).sort((a,b)=>a-b),
    [7,28,56,86,115,142,143,161,176,196,213,215,242,247,273,280])
  const totals=field=>['raw','slow'].map(role=>rows.reduce((s,z)=>s+z[role][field],0))
  assert.deepEqual(totals('hit'),[5869,4418])
  assert.deepEqual(totals('onTime'),[30,13])
  assert.deepEqual(totals('finish'),[11,4])
})
