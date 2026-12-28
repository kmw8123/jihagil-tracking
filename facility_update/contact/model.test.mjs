import assert from 'node:assert/strict'
import test from 'node:test'
import {project} from './model.mjs'
import {walkGrid} from '../terrain/model.mjs'
import {read} from '../terrain/measure.mjs'
const start={point:[0,0,0],i:0,paid:-1}
const v={dx:.3,dz:.1,d:Math.hypot(.3,.1)}
const grid={pitch:.15,level:()=>'1F',walk:(w,x)=>({...w,i:1,point:[w.point[0]+x,0,0]})}

test('Slide tracks only physically realised motion, never the blocked component',()=>{
  assert.equal(walkGrid(grid,start,v),null)
  const r=project(grid,start,v)
  assert.ok(Math.abs(r.loss-.1)<1e-8)
  assert.ok(Math.abs(r.w.point[0]-.3)<1e-8)
  assert.equal(r.w.point[2],0)
  assert.equal(project({...grid,walk:w=>w},start,v),null)
})
test('Partial travel may not change floors or cross gates, transfer boundaries and restricted cells',()=>{
  const use=extra=>({...grid,walk:(...args)=>({...grid.walk(...args),...extra})})
  for(const g of [use({paid:0}),use({transferred:true}),{...grid,level:i=>i?'1F':'2F'},
    {...grid,manualRun:[false,true]}])assert.equal(project(g,start,v),null)
})
test('On free floor the old accepted position is preserved',()=>{
  const g={...grid,walk:(w,x,z)=>({...w,point:[w.point[0]+x,0,w.point[2]+z]})}
  assert.deepEqual(project(g,start,v),{w:walkGrid(g,start,v),loss:0})
})
test('Contact study has paired denominators and archived reference values',()=>{
  const a=read('../contact/summary.json'),ref=read('../exit_confirm/summary.json')
  assert.equal(a.count,194)
  assert.ok(a.checks>=24)
  for(const [k,m] of Object.entries(a.totals)){
    assert.deepEqual(a.control[k],ref.totals[k+'_course'])
    assert.equal(m.hit5+m.missed+m.wrongXY+m.wrongFloor+m.both,m.points)
    assert.equal(m.hit5-a.control[k].hit5,a.comparison[k].gained-a.comparison[k].lost)
    assert.ok(a.events[k].empty<=m.walks)
  }
})
