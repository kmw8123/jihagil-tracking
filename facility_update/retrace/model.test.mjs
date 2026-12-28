import assert from 'node:assert/strict'
import test from 'node:test'
import {read} from '../terrain/measure.mjs'
import {prior} from '../floor_bank/experiment.mjs'
import {replay as control} from '../exit_confirm/model.mjs'
import {replay} from './model.mjs'

function make(wall){
  const xyz=i=>[i*.1,0,0]
  const grid={pitch:.1,level:()=>'1F',xyz,nearest:()=>0,walk:(w,dx,dz)=>{
    const x=w.point[0]+dx,i=Math.round(x*10)
    return dz||x>wall*.1+1e-9||x<0?w:{...w,i,point:[x,0,0]}
  }}
  return {map:{pinned:true,scene:true,links:[]},origin:{point:xyz(0),paid:false,floor:'1F'},
    prior,grid,probe:()=>null,observations:Array.from({length:11},(_,i)=>({ms:i*500,pressure:1000,delta:[i ? .4 : 0,0]}))}
}
test('Cannot cross a wall or invent a gate',()=>{
  const {path,stats}=replay(make(0))
  assert.equal(stats.attempts,1)
  assert.equal(stats.restarts,0)
  assert.ok(path.slice(1).every(p=>p.pending&&!p.event))
  for(const p of path)assert.deepEqual(p.point,[0,0,0])
})
test('No pressure cannot trigger replay',()=>{
  const x=make(75)
  x.observations[3].pressure=null
  const {path,stats}=replay(x)
  assert.equal(stats.attempts,0)
  assert.ok(path.slice(3).every(p=>p.pending&&!p.event))
})
test('A shorter history can continue without rewriting issued positions',()=>{
  let found=false
  for(let limit=24;limit<=39;limit++){
    const x=make(limit)
    const {path,stats}=replay(x)
    if(!stats.restarts)continue
    found=true
    assert.ok(control(x,true).confirmed.at(-1).pending)
    for(const [i,s] of path.entries()){
      assert.ok(!s.event&&s.point[0]<=limit*.1+1e-9)
      assert.deepEqual(replay({...x,observations:x.observations.slice(0,i+1)}).path,path.slice(0,i+1))
    }
  }
  assert.equal(found,true)
})
test('Every comparison accounts for the old control, omissions and losses',()=>{
  const r=read('../retrace/summary.json'),ref=read('../exit_confirm/summary.json')
  assert.equal(r.count,194)
  assert.ok(r.checks>=24)
  for(const [k,v] of Object.entries(r.totals)){
    assert.deepEqual(r.control[k],ref.totals[k+'_course'])
    assert.equal(v.hit5+v.wrongFloor+v.wrongXY+v.both+v.missed,v.points)
    assert.equal(v.hit5-r.control[k].hit5,r.comparison[k].gained-r.comparison[k].lost)
    assert.ok(r.events[k].walksRecovered<=v.walks)
    assert.ok(r.events[k].restarts<=r.events[k].attempts)
  }
})
