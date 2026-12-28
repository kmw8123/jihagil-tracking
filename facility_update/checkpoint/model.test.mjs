import assert from 'node:assert/strict'
import test from 'node:test'
import {read} from '../terrain/measure.mjs'
import {prior} from '../floor_bank/experiment.mjs'
import {tracker} from './model.mjs'

const origin={point:[0,0,0],floor:'1F',paid:false}
const xyz=i=>[i*.125,0,0]
const map={scene:true,pinned:true,links:[]}
const corridor=max=>({pitch:.125,level:()=>origin.floor,xyz,nearest:()=>0,
  walk:(w,x,z)=>{
    const t=w.point[0]+x
    if(z||t>max||t<0)return w
    return {...w,i:Math.round(t/.125),point:[t,0,0]}
  }})
function run(n,max,gap=-1){
  const t=tracker({grid:corridor(max),prior,origin,map,probe:()=>null})
  const path=[]
  for(let i=0;i<n;i++){
    path.push(t.step({ms:i*500,delta:[i ? .5 : 0,0],pressure:gap===i?null:1000}))
    assert.ok(t.saved.length<=15)
  }
  return {path,t}
}
test('Past positions are fixed, stored history has a hard bound and cannot cross a wall',()=>{
  const a=run(38,15)
  assert.ok(a.t.longAttempts>0)
  assert.ok(a.path.at(-1).pending)
  for(const x of a.path)assert.ok(x.point[0]<=15&&!x.paid&&!x.event)
  for(const n of [12,31,33,35,36,37])assert.deepEqual(run(n,15).path,a.path.slice(0,n))
})
test('A pressure gap discards previous replay candidates immediately',()=>{
  const {t,path}=run(22,10,19)
  assert.equal(t.saved.length,0)
  assert.equal(t.history.length,0)
  assert.ok(path.slice(19).every(x=>x.pending))
})
test('The lift and history study matches the original engine run without changing prior hits',()=>{
  const r=read('../checkpoint/summary.json'),old=read('../next_paths/summary.json')
  assert.equal(r.n,193)
  assert.equal(r.checks,3*r.n)
  for(const name of ['normal','elevator']){
    const k='joint_'+name
    assert.deepEqual(r.totals[k],old.totals[k])
    assert.deepEqual(r.stop[k],old.stop[k])
    for(const method of ['lift','checkpoint']){
      const q=method+'_'+name
      assert.equal(r.comparison[q].lost,0)
      assert.equal(r.totals[q].hit5-r.totals[k].hit5,r.comparison[q].gained)
      assert.equal(r.totals[q].rideEarly,0)
    }
  }
})
