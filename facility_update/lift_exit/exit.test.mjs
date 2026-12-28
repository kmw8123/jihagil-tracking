import assert from 'node:assert/strict'
import test from 'node:test'
import {readFileSync} from 'node:fs'
import {watchExit} from './model.mjs'
import {walk} from './scenes.mjs'

const read=file=>JSON.parse(readFileSync(new URL(file,import.meta.url)))
const prior={speed_log:.097,angle_rad:.255}
const east=[1,0],west=[-1,0],north=[0,1]
const yes=(n,points)=>({crossings:0,paid:n.paid,point:points.at(-1)})
const block=()=>null
function layout({inlet=[north],outlet=[east,west],probe=block}={}){
  const n=(h=0)=>({floor:h,point:[0,h,0],paid:false})
  const from=n(),to=n(4)
  const link={kind:'elevator',directionId:'travel',from,to,eligible:true,directionKnown:true}
  const lift={a:from,b:to,kind:'elevator',link}
  function open(a,axis){
    const e={a,b:{...a},len:6,kind:'walk',axis}
    e.back={...e,a:e.b,b:a,back:e,axis:axis.map(v=>-v)}
    return e
  }
  const entry=inlet.map(a=>open(from,a)),exit=outlet.map(a=>open(to,a))
  const graph={at:a=>[a],next:p=>p===from?[...entry,lift]:p===to?exit:[]}
  const observer=watchExit({prior,graph,probe},link)
  const tick=(axis,extra={})=>observer({pressure:1000,delta:axis.map(x=>.5*x),...extra})
  return {tick,exit,link,graph,entry}
}

test('a legal opposite corridor preserves the same lift and floor',()=>{
  const {tick,exit}=layout()
  const first=tick(west)
  assert.equal(first.best.e,exit[1])
  assert.equal(first.decisive,false)
  tick(west)
  assert.equal(tick(west).decisive,true)
  assert.equal(layout({outlet:[east]}).tick(west).landings,0)
})
test('a reversed first reading is provisional, not a new ride',()=>{
  const {tick,exit}=layout()
  assert.equal(tick(west).best.e,exit[1])
  const q=tick(east)
  assert.equal(q.best.e,exit[0])
  assert.equal(q.best.repair,true)
  assert.equal(q.best.returned,false)
  assert.equal(q.decisive,false)
})
test('a return takes an outward leg, reverse access and evidence of progress back to the same door',()=>{
  for(const enabled of [true,false]){
    const {tick,exit}=layout()
    if(!enabled)exit[0].back=null
    for(let i=0;i<4;i++)assert.ok(!tick(east).best.returned)
    for(let i=0;i<2;i++)assert.ok(!tick(west).best?.returned)
    const last=tick(west)
    if(enabled)assert.equal(last.best.returned,true)
    else assert.equal(last.best,null)
    const path=walk(exit[0],true)
    assert.equal(path[3][0],2)
    assert.equal(path[7][0],0)
  }
})
test('nearly parallel outlets stay ambiguous until enough evidence',()=>{
  const diagonal=[Math.SQRT1_2,Math.SQRT1_2]
  const {tick,exit}=layout({outlet:[east,diagonal]})
  assert.equal(tick([Math.cos(.4),Math.sin(.4)]).landings,2)
  for(let i=0;i<6;i++)tick(east)
  assert.equal(tick(east).best.e,exit[0])
})
test('both source graph and 3D surface can retain the nonboarding hypothesis',()=>{
  for(const config of [{inlet:[east]},{probe:yes},{probe:null}]){
    const {tick}=layout(config)
    for(let i=0;i<5;i++)assert.equal(tick(east).decisive,false)
  }
})
test('unregistered facilities, unsafe edges and invalid readings cannot confirm',()=>{
  const {graph,link,tick,exit}=layout()
  for(const k of ['simulationOnly','observationOnly','eligible','directionKnown']){
    assert.equal(watchExit({graph,prior},{...link,[k]:!link[k]}),undefined)
  }
  exit[0].b.paid=true
  assert.equal(watchExit({graph,prior},link)({pressure:1000,delta:[.5,0]}).landings,0)
  assert.equal(tick(east,{pressure:NaN}),undefined)
  assert.equal(tick(east),undefined)
  const a=layout()
  a.tick(east)
  assert.equal(a.tick(east,{pressure:998}),undefined)
})
test('route and label hints cannot affect a prefix',()=>{
  const a=layout(),b=layout()
  for(const axis of [west,west,west,west,east,east,east]){
    assert.deepEqual(a.tick(axis),b.tick(axis,{destination:'other',trueFloor:0,ride:false}))
  }
})

const sum=o=>Object.values(o).reduce((n,d)=>n+d,0)
for(const label of ['base','fresh']){
  test(label+' replays prior reversed-heading offers with the original denominators',()=>{
    const r=read(label+'.json'),old=read('../lift_distance/'+label+'.json')
    assert.ok(r.synthetic&&!r.fieldVerified)
    assert.equal(r.routes,188)
    for(const [mode,t] of Object.entries(r.totals)){
      assert.equal(t.rides,452)
      const ref=old.totals[mode].changes
      assert.equal(t.retained,ref.controls.reverseExit)
      assert.equal(t.extra,ref.synthetic.extra)
      assert.ok(t.active<=t.extra)
      for(const name of ['matchingLift','twoDistinctArcs','oppositeEdgeSupported','literalFlipSupported','emitted'])assert.equal(t[name],t.retained)
      assert.equal(t.allowsActual,0)
      assert.equal(t.at1.within3,t.retained)
      assert.equal(t.at5.within3,t.retained)
      assert.equal(sum(t.at1),t.retained)
      assert.equal(sum(t.at5),t.retained)
      assert.equal(t.retained,(r.bySite.ddp[mode].retained??0)+(r.bySite.wangsimni[mode].retained??0))
    }
  })
}
for(const condition of ['exact','drift']){
  test(condition+' scores every registered outlet, return and deferred location',()=>{
    const r=read('scenes.json'),t=r.totals[condition],b=r.parts[condition]
    assert.ok(r.synthetic&&!r.fieldVerified)
    assert.equal(r.inventory.ddp.directions,12)
    assert.equal(r.inventory.wangsimni.directions,24)
    assert.equal(t.exit.runs,t.firstFlipped.runs)
    assert.equal(t.back.runs,t.quick.runs)
    assert.equal(t.pressureOnly.runs,t.flat.runs)
    for(const [kind,x] of Object.entries(t)){
      assert.equal(b.up[kind].runs+b.down[kind].runs,x.runs)
      assert.equal(b.branching[kind].runs+b.single[kind].runs,x.runs)
      assert.equal(b.ddp[kind].runs+b.wangsimni[kind].runs,x.runs)
      for(const mode of ['distinct','decisive']){
        assert.equal(x[mode].correct+x[mode].false+x[mode].held,x.runs)
        assert.equal(sum(x[mode].tick),x.runs)
      }
      assert.ok(x.decisive.claimed<=x.distinct.claimed)
      assert.equal(sum(x.firstUniqueTick),x.runs)
      assert.equal(sum(x.returnTick),x.runs)
      for(const i of [1,2,4,10]){
        const q=x['tick'+i]
        assert.equal(sum(q.original),x.runs)
        assert.equal(sum(q.projected),x.runs)
        assert.ok(q.unique+q.multiple<=q.observed)
      }
    }
  })
}

import {displayFallback} from './display.mjs'
test('a guarded fallback only fills missing output after three observations of movement',()=>{
  const {tick}=layout()
  const pending={pending:true,event:null},live={pending:false,event:null}
  const a=tick(west),b=tick(east),c=tick(east)
  assert.equal(displayFallback(pending,a),pending)
  assert.equal(displayFallback(pending,b),pending)
  assert.equal(displayFallback(live,c),live)
  const d=displayFallback(pending,c)
  assert.ok(!d.pending&&d.provisional)
  assert.equal(d.event,null)
  assert.ok(pending.pending)
  const other=layout({probe:yes})
  other.tick(west);other.tick(east)
  assert.equal(displayFallback(pending,other.tick(east)),pending)
})
test('same readings on different physical floors remain a source of false positives',()=>{
  const r=read('scenes.json')
  for(const t of Object.values(r.totals)){
    assert.equal(t.identical.runs,32)
    assert.equal(t.identical.runs,t.identical.falseRide)
    assert.equal(t.identical.decisive.false,0)
    assert.equal(t.pressureOnly.decisive.false,0)
    assert.equal(t.flat.falseRide,0)
    assert.equal(t.quick.rightReturn??0,0)
  }
  const f=r.totals.drift
  assert.equal(f.back.rightReturn,88)
  assert.equal(f.firstFlipped.uniqueWrongAtFirst,30)
  assert.equal(f.firstFlipped.firstErrorFixed,28)
  assert.equal(f.firstFlipped.tick10.wrongOutlet,0)
  assert.equal(f.quick.tick10.wrongOutlet,22)
})
test('all display scores keep failed, omitted, deflected and ambiguous cases',()=>{
  const r=read('display.json'),original=read('scenes.json')
  assert.ok(r.synthetic&&!r.fieldVerified)
  assert.equal(r.quick.tested,90)
  for(const [name,t] of Object.entries(r.results))for(const [k,s] of Object.entries(t)){
    if(k!=='identicalFlipped'){
      const q=original.totals[name][k]
      assert.equal(q.runs,s.runs)
      assert.equal(s.original.end.hit3,q.tick10.original.hit3??0)
    }
    for(const v of ['original','guarded','heading']){
      const m=s[v]
      for(const z of ['ticks','end']){
        const a=m[z]
        assert.equal(a.hit5+a.over5+a.floor+a.pending,a.all)
        assert.equal(a.all,s.runs*(z==='ticks'?10:1))
        assert.ok(a.hit3>=s.original[z].hit3)
        assert.ok(a.hit5>=s.original[z].hit5)
      }
      assert.equal(m.ticks.pending+(m.added??0),s.original.ticks.pending)
    }
  }
})

test('a rapid U-turn and a sign error followed by a pause have the same possible inputs',()=>{
  const d=read('display.json')
  assert.equal(d.quick.indistinguishable,d.quick.tested)
  for(const [kind,m] of Object.entries(d.results)){
    assert.ok(m.identicalFlipped.heading.bad>0)
    assert.equal(m.identicalFlipped.guarded.added??0,0)
    assert.equal(m.firstFlipped.guarded.added,20)
    assert.equal(m.firstFlipped.guarded.bad,0)
    assert.equal(m.firstFlipped.guarded.end.hit5,kind==='drift'?62:64)
    for(const k of ['exit','quick','back','flat','pressureOnly','identical'])
      assert.deepEqual(m[k].guarded,m[k].original)
  }
})
