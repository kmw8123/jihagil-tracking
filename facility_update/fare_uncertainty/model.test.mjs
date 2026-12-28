import test from 'node:test'
import assert from 'node:assert/strict'
import {ProjectedError,FareGuard} from './model.mjs'
import {read} from '../terrain/measure.mjs'
import {prior} from '../floor_bank/experiment.mjs'

test('Online normal projection matches a complete double sum including pauses and reversal',()=>{
  const c=new ProjectedError(prior),prefix=[]
  for(const v of [[.2,.1],[-.5,1],[1,0],[0,0],[-1,0],[.65,.25]]){
    c.advance(v)
    prefix.push(v)
    for(const axis of [[1,0],[0,1],[.6,.8],[-1,0]]){
      const [x,z]=axis
      let d=0
      for(const [i,[a,b]] of prefix.entries())for(const [j,[u,w]] of prefix.entries())
        d+=c.rho**Math.abs(i-j)*(prior.speed_log**2*(a*x+b*z)*(u*x+w*z)+prior.angle_rad**2*(a*z-b*x)*(u*z-w*x))
      assert.ok(Math.abs(c.variance(axis)-d)<1e-8)
    }
  }
  c.reset()
  assert.equal(c.variance([.6,.8]),0)
  assert.equal(c.margin(null),Infinity)
  assert.equal(c.margin([0,0]),Infinity)
})
test('A tangent movement never counts as opening a fare gate',()=>{
  const origin={point:[0,0,0],floor:'1F',paid:false}
  const t=new FareGuard({prior,origin,map:{scene:true,pinned:true,links:[]},
    grid:{pitch:.15,nearest:()=>0,level:()=>origin.floor,xyz:()=>origin.point}})
  const row={...origin,paid:true,ms:0,pending:false}
  const event={kind:'gate',from:{axis:[1,0]},center:[0,0,0],to:row}
  const v=t.v
  for(let j=1;j<=12;j++){
    const r=v.step({...row,ms:500*j,point:[.1,0,j],event:j===1?event:null},{delta:[0,1]})
    assert.ok(r.pending&&!r.event&&!r.paid)
  }
  const yes=v.step({...row,point:[1.5,0,12],event:null},{delta:[1.4,0]})
  assert.equal(yes.event,event)
  assert.equal(v.wait.length,0)
})
test('Both groups keep all missing ticks, matched control and stop cases',()=>{
  for(const file of ['regression','third']){
    const d=read('../fare_uncertainty/'+file+'.json')
    assert.equal(d.checks,4*d.n)
    assert.ok(!d.fieldVerified)
    assert.ok(d.n>0)
    const ref=read('../short_gap/summary.json')
    for(const k of Object.keys(d.totals)){
      const m=d.totals[k],mode=k.split('_')[1]
      const ctrl=d.totals['joint_'+mode]
      assert.equal(m.points,ctrl.points)
      assert.equal(m.noCabinReference,ctrl.noCabinReference)
      assert.equal(m.points,m.missed+m.hit5+m.wrongXY+m.wrongFloor+m.both)
      assert.equal(d.stop[k].cases,m.walks)
      if(d.comparison[k])assert.equal(m.hit5-ctrl.hit5,d.comparison[k].gained-d.comparison[k].lost)
      if(file==='regression'&&ref.totals[k])assert.deepEqual(m,ref.totals[k])
    }
  }
})
