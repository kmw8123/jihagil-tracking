import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import test from 'node:test'
import {history} from '../lift_history/model.mjs'
import {paths,candidate,consistent,profile,pair} from './model.mjs'
import {restore} from '../lift_history/model.mjs'

const p0={angle_rad:.255,speed_log:.097}
const shaft=[0,.32,.8,1.7,2.4,3.5,3.9,4,4,4,4]
const east=[.7,0],north=[0,.5]
const deltas=Array(450).fill(east)
function layout(len=326.5){
  const n=(id,x,y=0,z=0)=>({id,point:[x,y,z],floor:y?1:0,paid:false})
  const a=n(0,0),b=n(1,len),c=n(2,len,4),d=n(3,len,4,8)
  const span=(id,a,b,axis,len,kind='walk')=>({id,a,b,axis,len,kind,back:null})
  const u=span(0,a,b,[1,0],len)
  const li=span(1,b,c,null,0,'elevator')
  li.link={directionId:'up',eligible:true,directionKnown:true,kind:'elevator',from:b,to:c}
  const v=span(2,c,d,[0,1],8)
  const graph={at:()=>[a],next:n=>n===a?[u]:n===b?[li]:n===c?[v]:[]}
  const input={graph,origin:a,prior:p0}
  const p={...a,node:a,s:0,since:0,queue:[],key:'',cost:0}
  return {p,u,li,v,input,graph}
}

function propose(plan,params={}){
  const {p,graph}=plan
  const {anchor=[p],steps=deltas,heights=shaft,delta=north,old=[]}=params
  return candidate(graph,p0,anchor,steps,{list:[],old,heights},delta)
}
test('correlated errors accumulate over multiple consecutive inputs only',()=>{
  const m=profile([east,east],p0)
  assert.ok(Math.abs(m.sd-p0.speed_log*.7*Math.sqrt(3.6))<1e-8)
  assert.ok(!profile([[2,0]],p0))
  assert.ok(!profile([[0,0]],p0))
  assert.ok(!profile([[NaN,0]],p0))
  for(const value of [1,0])assert.equal(propose(layout(),{steps:Array(value).fill(east)}),undefined)
})
test('the same door is not authorized by a large final mismatch alone',()=>{
  const good=layout(),{p,graph}=good
  const m=profile(deltas,p0)
  assert.ok(3*m.sd>11.5)
  assert.ok(consistent(m,paths(graph,p,340)[0],p0))
  const ok=propose(good)
  assert.equal(restore(ok,north,graph).e,good.li)
  assert.equal(propose(layout(341)),undefined)
  for(const side of [north,[-.7,0]]){
    assert.equal(propose(good,{steps:Array(450).fill(side)}),undefined)
    assert.equal(propose(good,{steps:[...deltas.slice(0,-4),side,side,side,side]}),undefined)
  }
})
test('initial support cannot punch through a blocking gate, different fare or unreleased door',()=>{
  for(const kind of ['gate','stairs']){
    const scene=layout();scene.u.kind=kind
    assert.equal(propose(scene),undefined)
  }
  for(const flag of ['eligible','directionKnown','simulationOnly','observationOnly']){
    const scene=layout();scene.li.link[flag]=!scene.li.link[flag]
    assert.equal(propose(scene),undefined)
  }
  const a=layout()
  a.li.b.paid=true
  assert.equal(propose(a),undefined)
  const b=layout()
  b.u.b.floor=2
  assert.equal(propose(b),undefined)
  const c=layout()
  c.graph.next=()=>[]
  assert.equal(propose(c),undefined)
})
test('pressure alone, other doors, conflicting histories and incompatible movement hold',()=>{
  const s=layout()
  for(const heights of [[0,0,0,0],shaft.map(q=>-q),[0,1,2,1,2,3,4,4],[0,1,null,4],[0,0,4,4]]){
    assert.equal(propose(s,{heights}),undefined)
  }
  for(const delta of [[0,0],[0,-.5],[.5,0]])assert.equal(propose(s,{delta}),undefined)
  assert.equal(propose(s,{anchor:[s.p,{...s.p,key:'other'}]}),undefined)
  const competing={...s.li,link:{...s.li.link,directionId:'second'}}
  assert.equal(propose(s,{old:[{list:[{e:competing,p:s.p}]}]}),undefined)
  const next=s.graph.next
  s.graph.next=n=>n===s.li.a?[s.li,competing]:next(n)
  assert.equal(propose(s),undefined)
})

function exercise(heights=shaft,exit=north,heading=east){
  const {input}=layout(),f=pair(input),xs=[]
  function add(delta,h){xs.push({ms:xs.length*500,delta,pressure:1000*Math.exp(-h/8434.5)})}
  for(let i=0;i<450;i++)add(heading,0)
  for(const h of heights)add([0,0],h)
  if(exit)for(let i=0;i<5;i++)add(exit,heights.at(-1))
  const all=xs.map(x=>f.step(x))
  return {all,xs,f}
}
test('paired execution reproduces extended and waits for evidence before recovery',()=>{
  const {all,xs,f}=exercise()
  assert.equal(f.extra.length,1)
  assert.equal(all.filter(y=>y[0].event).length,0)
  assert.equal(all.filter(y=>y[1].event).length,1)
  assert.equal(all.at(-1)[1].floor,1)
  const g=pair(layout().input),old=history(layout().input)
  const n=450+shaft.length
  assert.deepEqual(xs.slice(0,n).map(x=>g.step(x)),all.slice(0,n))
  assert.equal(g.extra.length,0)
  for(const [j,x] of xs.entries())assert.deepEqual(old.step(x),all[j][0])
})
test('negative controls cannot trigger the rescue branch',()=>{
  for(const x of [[shaft.map(()=>0)],[shaft.map(q=>-q)],[shaft,[0,-.5]],[shaft,null],
    [shaft,north,[-.7,0]],[shaft.concat(shaft.slice().reverse())],[shaft.slice(0,4)]]){
    const {f,all}=exercise(...x)
    assert.equal(f.extra.length,0)
    assert.ok(!all.some(y=>y[1].event))
  }
})

test('matching pressure from other causes is indistinguishable without further sensors',()=>{
  const {all,xs}=exercise(),f=pair(layout().input)
  // Inject misleading metadata. It cannot change the sensor-only response.
  for(const [i,x] of xs.entries()){
    assert.deepEqual(f.step({...x,target:'elsewhere',truth:'level',route:[],vertical:false}),all[i])
  }
  assert.equal(f.extra.length,1)
})
test('an interruption, a long hold or an invalid pressure cannot bridge a stale anchor',()=>{
  const s=layout()
  const short=Array(24).fill(east)
  for(const ys of [shaft.concat(Array(120).fill(4)),[0,.32,null,2.9,3,4,4,4]]){
    assert.equal(propose(s,{heights:ys}),undefined)
  }
  const f=pair(s.input)
  for(const [i,delta] of short.entries())f.step({ms:500*i,delta,pressure:1000})
  assert.ok(f.context.anchor)
  f.step({ms:500*short.length,delta:east,pressure:NaN})
  assert.equal(f.context.anchor,null)
  assert.equal(f.context.steps.length,0)
})
test('spatially close parallel corridors with no legal path cannot seed a lift',()=>{
  const s=layout(),{graph,u,li}=s
  const next=graph.next
  const other={...li.a,id:9,point:[u.len,0,.1]}
  graph.next=n=>n===li.a?[]:n===other?[{...li,a:other}]:next(n)
  assert.equal(propose(s),undefined)
})
test('a legal detour must agree with the whole walk even if both paths share a final heading',()=>{
  const scene=layout(315)
  const steps=[...Array(224).fill([-.7,0]),...deltas.slice(224)]
  assert.equal(propose(scene,{steps}),undefined)
  const x={...scene.p,arc:scene.u,node:null,s:4,point:[4,0,0]}
  const [route]=paths(scene.graph,x,315)
  assert.equal(route.d,311)
  assert.ok(consistent(profile(deltas,p0),route,p0))
})

const read=name=>JSON.parse(readFileSync(new URL(name,import.meta.url)))
const add=o=>Object.values(o??{}).reduce((s,v)=>s+v,0)
const sum=(dest,src={})=>{for(const [k,v] of Object.entries(src))dest[k]=(dest[k]??0)+v;return dest}
for(const [name,missed,distance] of [['base',168,39],['fresh',141,27]]){
  test(name+' pairs all route, device, ride and missing-point denominators',()=>{
    const r=read(name+'.json'),old=read('../lift_history/'+name+'-summary.json')
    assert.equal(r.synthetic,true)
    assert.equal(r.fieldVerified,false)
    const failures={}
    for(const pos of ['centre','side']){
      const {base,trial,changes}=r.totals[pos]
      const xs=Object.entries(r.groups)
      sum(failures,changes.failed)
      const lift=Object.entries(r.devices[pos]).filter(([k])=>k.includes('_elevator/'))
      assert.equal(Object.keys(r.devices[pos]).length,46)
      assert.equal(lift.length,18)
      for(const [group,record] of xs){
        const t=record[pos]
        assert.deepEqual(t.base.total,old.groups[group][pos].extended.t)
        if(group.endsWith('_stairs'))assert.deepEqual(t.base,t.trial)
      }
      for(const key of ['base','trial']){
        const totals={},c=r.totals[pos][key].checks
        for(const [,o] of xs)sum(totals,o[pos][key].total)
        assert.deepEqual(totals,r.totals[pos][key].total)
        assert.equal(totals.runs,281)
        assert.equal(totals.points,171076)
        assert.equal(totals.absent,8353)
        assert.equal(totals.hit5+totals.wrongXY+totals.wrongFloor+totals.both+totals.absent+totals.missed,totals.points)
        assert.equal(totals.rides,645)
        assert.equal(totals.recovered+totals.open,totals.dropped)
        assert.equal(c.attempts,c.correct+c.overdue+c.wrong)
        assert.equal(lift.reduce((s,[,d])=>s+d[key].rides,0),452)
        const missed=add(changes.failed)+(key==='trial'?add(changes.lost)-add(changes.newHits):0)
        assert.equal(lift.reduce((s,[,d])=>s+d[key].onTime,0),452-missed)
      }
      assert.equal(trial.total.hit5,base.total.hit5+trial.checks.gained-trial.checks.lost)
      const x=changes.controls
      assert.equal(x.attempts,452)
      assert.ok(x.available<=x.attempts)
      assert.equal(changes.synthetic.extra,add(changes.directWay)+changes.synthetic.otherAttempt)
    }
    assert.equal(add(failures),missed)
    assert.equal(failures.distance,distance)
    assert.deepEqual(failures,read('../lift_residual/'+name+'.json').missed.stage)
  })
}

test('opposite outlet is legal only when an actual walk edge allows that bearing',()=>{
  const s=layout(),back=[0,-.5],next=s.graph.next
  assert.equal(propose(s,{delta:back}),undefined)
  const other={...s.v.b,id:4,point:[s.v.b.point[0],4,-8]}
  const edge={...s.v,id:3,axis:[0,-1],b:other}
  s.graph.next=n=>n===s.li.b?[s.v,edge]:next(n)
  assert.equal(restore(propose(s,{delta:back}),back,s.graph).e,s.li)
  edge.kind='gate'
  assert.equal(propose(s,{delta:back}),undefined)
})
for(const [seed,a,b] of [
  ['base',[14,20,36,4252,122,15,27],[18,26,40,4558,209,17,29]],
  ['fresh',[10,15,26,3017,0,9,37],[11,25,38,4201,230,14,39]]]){
  test(seed+' retains controls, gains and newly exposed horizontal errors',()=>{
    const r=read(seed+'.json')
    for(const [pos,expected] of [['centre',a],['side',b]]){
      const {base,trial,changes:c}=r.totals[pos]
      assert.deepEqual([c.direct.distance,c.synthetic.extra,add(c.newHits),trial.checks.gained,
        trial.total.wrongXY-base.total.wrongXY,trial.total.jumps-base.total.jumps,
        c.controls.reverseExit],expected)
      assert.equal(c.synthetic.extra,add(c.direct))
      assert.deepEqual(c.newAttempts,c.direct)
      assert.equal(c.synthetic.otherAttempt,0)
      assert.equal(add(c.lost),0)
      assert.equal(trial.checks.lost,0)
      assert.equal(trial.checks.wrong+trial.checks.noMatch+trial.checks.overdue,0)
      assert.equal(trial.checks.additionalEarly+trial.checks.extraWrongGate,0)
      for(const k of ['gateEarly','gateWrong','both','wrongFloor','early','unmatched'])
        assert.equal(trial.total[k],base.total[k])
      for(const k of ['flat','pulse','reverseHeight','reversal','noExit','reverseApproach','partial'])
        assert.equal(c.controls[k],0)
    }
  })
}
