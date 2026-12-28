import test from 'node:test'
import assert from 'node:assert/strict'
import {prior} from '../floor_bank/experiment.mjs'
import {coast,both,height} from './model.mjs'
import {read} from '../terrain/measure.mjs'

const origin={point:[0,0,0],floor:'1F',paid:false}
const pose={w:{point:origin.point,i:0,paid:-1},rx:0,rz:0,events:[],length:0,key:'',level:'1F',cost:0}
const floor={pitch:.125,level:()=>'1F',xyz:i=>[i*.125,0,0],nearest:()=>0,
  walk:(w,x,z)=>{
    const a=w.point[0]+x
    if(z||a>2||a<0)return w
    return {...w,i:Math.round(a/.125),point:[a,0,0]}
  }}
const input={grid:floor,origin,map:{pinned:true,scene:true,links:[]},probe:()=>null,prior}
const v={delta:[.5,0]}
function walk(factory,seq){
  const t=factory(input)
  const path=seq.map(([dx,y=0],i)=>t.step({delta:[dx,0],pressure:y==null?null:1000*Math.exp(-y/8434.5),ms:500*i}))
  return {path,t}
}
test('No vertical reassignment on misaligned pressure, missing observations or a fare edge',()=>{
  const test=(g,h)=>coast(g,[pose],v,h,prior,false,0)
  const a=test(floor,.6)
  assert.ok(a.length&&a.every(q=>q.hold&&q.level==='1F'&&q.w.paid<0))
  for(const h of [null,1.3,NaN,Infinity])assert.deepEqual(test(floor,h),[])
  for(const term of [{paid:0},{transferred:true}])
    assert.deepEqual(test({...floor,walk:(...x)=>({...floor.walk(...x),...term})},.6),[])
})
test('A stationary or constantly blocked phone cannot advance through a wall',()=>{
  const seq=[[0],...[...Array(14)].map(()=>[.5])]
  const {path,t}=walk(both,seq)
  assert.ok(t.holds>0)
  assert.ok(path.every(r=>r.point[0]<=2&&!r.event&&!r.paid&&r.floor==='1F'))
  assert.ok(path.at(-1).pending)
  assert.equal(t.t.beam.length,0)
  assert.deepEqual(coast(floor,[pose],{delta:[0,0]},.7,prior,true,0),[])
})
test('A brief height mismatch can recover only after horizontal motion resumes',()=>{
  const seq=[[0],[.5],[.5,.7],[0],[.5]]
  const {path,t}=walk(height,seq)
  assert.ok(t.holds>0)
  assert.ok(path[2].pending&&path[3].pending)
  assert.ok(!path[4].pending)
  assert.deepEqual(walk(height,seq.slice(0,4)).path,path.slice(0,4))
  for(const y of [null,3])assert.ok(walk(height,[[0],[.5],[.5,y],[.5]]).path.at(-1).pending)
})
test('Full paired denominators, negative controls and prefix checks',()=>{
  const a=read('../short_gap/summary.json'),old=read('../checkpoint/summary.json')
  assert.equal(a.checks,4*a.n)
  assert.equal(a.n,193)
  for(const mode of ['normal','elevator']){
    assert.deepEqual(a.totals['checkpoint_'+mode],old.totals['checkpoint_'+mode])
    for(const test of ['height','both']){
      const k=test+'_'+mode,r=a.totals[k]
      assert.equal(r.points,r.hit5+r.missed+r.wrongXY+r.wrongFloor+r.both)
      assert.equal(r.walks,a.stop[k].cases)
      assert.equal(r.hit5-a.totals['joint_'+mode].hit5,a.comparison[k].gained-a.comparison[k].lost)
    }
  }
})
