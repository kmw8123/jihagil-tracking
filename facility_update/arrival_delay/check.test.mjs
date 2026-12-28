import assert from 'node:assert/strict'
import test from 'node:test'
import {readFileSync} from 'node:fs'
import {evidence,display,deferStationary,copy} from './display.mjs'
import {gradePass,gradeControl} from './measure.mjs'

// Dimensionless fixture, unrelated to either station.
const from={floor:'upper',paid:false,point:[0,0,0]}
const to={floor:'lower',paid:false,point:[2,-1,0]}
const l={directionId:'down',kind:'stairs',eligible:true,directionKnown:true,from,to}
const history=[{direction:'down',aligned:true,s:.6,height:-.2},
  {direction:'down',aligned:true,s:1.1,height:-.5}]
const node={arrival:l,...to,node:true,cost:0,queue:[],key:''}
const walk={...node,node:false,point:[2,-1,.5],arc:{kind:'walk',a:to,axis:[0,1]}}
const good=evidence([walk],history,-1,[0,.5])
test('door height alone does not support a turn, direction and fare must agree',()=>{
  assert.equal(evidence([node],history,-1,[.5,0]).turn,false)
  assert.equal(good.turn,true)
  for(const b of [{...walk,paid:true},{...walk,floor:from.floor},{...walk,queue:[1]},
    {...walk,arrival:{...l,directionKnown:false}},{...walk,arrival:{...l,simulationOnly:true}}]){
    assert.equal(evidence([b],history,-1,[0,.5]),undefined)
  }
  assert.equal(evidence([walk,{...walk,key:'opposing'}],history,-1,[0,.5]),undefined)
  assert.equal(evidence([walk],history.slice(1),-1,[0,.5]),undefined)
  assert.equal(evidence([walk],history,NaN,[0,.5]),undefined)
  assert.equal(evidence([walk],history,-1,[0,-.5]),undefined)
})
test('provisional channel never changes raw, avoids duplicate and holds a stationary announcement',()=>{
  const raw=Object.freeze({pending:true,ms:500,event:null}),s={}
  const lead=display(s,raw,good,'turn')
  assert.equal(lead.event,l)
  assert.equal(raw.pending,true)
  const final=Object.freeze({...lead,ms:1000})
  assert.equal(display(s,final,null,'turn').event,null)
  assert.equal(final.event,l)
  const idle={}
  assert.equal(deferStationary(idle,final,node,[0,0],-1).pending,true)
  assert.equal(deferStationary(idle,{...final,event:null,ms:1500},walk,[0,.5],-1).event,l)
})
test('causal branches do not share mutable history or transition queues',()=>{
  const src={filter:{beam:[node],h:[-1]},history,fast:{},turn:{},exit:{},level:{},quiet:{}}
  const branch=copy(src)
  branch.filter.beam[0].queue.push(1)
  branch.filter.h.push(1)
  branch.history.pop()
  assert.equal(src.filter.beam[0].queue.length,0)
  assert.equal(src.filter.h.length,1)
  assert.equal(src.history.length,2)
})
test('missed positions, early floor, and premature notices remain failures',()=>{
  const s={},neg={},span={start:0,end:2,link:l}
  const path=[from,{...to,event:l},{pending:true},to]
  gradePass(s,path,[from,null,to,to],span)
  assert.equal(s.prematureFloor,1)
  assert.equal(s.prematureCue,1)
  assert.equal(s.delay.s0.missing,1)
  assert.equal(s.delay.s0.byTime5,0)
  assert.equal(s.delay['s0.5'].same5,1)
  assert.equal(s.delay.s5.absent,1)
  gradeControl(neg,path.slice(0,3),span)
  assert.equal(neg.targetCue,1)
  assert.equal(neg.endMissing,1)
})
test('aggregate counts, locked mode 2 and stationary tradeoff',()=>{
  const buf=readFileSync(new URL('result.json',import.meta.url))
  assert.ok(buf.length<510000)
  const r=JSON.parse(buf)
  const small=x=>{
    if(Array.isArray(x))assert.ok(x.length<=100)
    if(x&&typeof x==='object')for(const v of Object.values(x))small(v)
  }
  small(r)
  assert.equal(r.fieldVerified,false)
  for(const s of [r.first,r.second]){
    assert.equal(s.walks,16)
    assert.equal(s.lockedTurns,16)
    for(const k of ['raw','fast','exit','turn','level','quiet']){
      const v=s[k]
      assert.equal(v.points,8078)
      assert.equal(v.absent,684)
      assert.equal(v.points,v.hit5+v.missed+v.absent+v.wrongXY+v.wrongFloor+v.both)
      assert.equal(v.stairs.count,36)
      for(const a of Object.values(v.stairs.delay)){
        assert.equal(a.total,36)
        assert.equal(a.total,['missing','wrongFloor','same5','far','absent'].reduce((n,x)=>n+(a[x]??0),0))
      }
      for(const c of Object.values(v.controls))assert.equal(c.n,36)
    }
    assert.equal(s.turn.stairs.prematureCue,0)
    assert.equal(s.turn.stairs.relapse,0)
    assert.deepEqual(s.turn.controls,s.raw.controls)
    assert.ok(s.turn.stairs.delay['s0.5'].same5>s.raw.stairs.delay['s0.5'].same5)
    assert.ok(s.quiet.controls.shortStop.wrongFloor<s.raw.controls.shortStop.wrongFloor)
    assert.ok(s.quiet.controls.trueStop.correctAt5<s.raw.controls.trueStop.correctAt5)
  }
  assert.deepEqual(['raw','turn'].map(k=>Object.keys(r.first[k].stairs.delay).map(d=>
    [r.first,r.second].reduce((a,s)=>a+(s[k].stairs.delay[d].same5??0),0))),
    [[0,8,43,64,65],[0,23,44,64,65]])
})
