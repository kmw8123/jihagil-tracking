import test from 'node:test'
import assert from 'node:assert/strict'
import {compile,fullMap,segments} from './map.mjs'
import {Filter,choices,stream} from './model.mjs'
import {readFileSync} from 'node:fs'
const start={point:[0,0,0],id:'a',floor:'F',paid:false}
const end={point:[126,0,0],id:'b',floor:'F',paid:false}
const span={id:'edge',from:start,to:end,link:{kind:'walk',oneWay:false},points:[start.point,end.point]}
const scene={engine:{spans:[span]}}
const probe=(a,steps)=>steps.every((p,i)=>Math.abs(p[0]-(steps[i-1]??a.point)[0])<60)?
  {point:steps.at(-1),paid:a.paid,crossings:0}:null
const input={graph:fullMap(scene,{}, {},probe),origin:start,prior:{angle_rad:.25,speed_log:.1}}
const sample=i=>({delta:[.55,0],ms:i*500,pressure:1013})
const load=name=>JSON.parse(readFileSync(new URL(name+'.json',import.meta.url)))
test('long corridors preserve intermediate collision checks in both directions',()=>{
  assert.equal(segments(start.point,end.point).length,3)
  assert.equal(compile(scene,{},{},probe).stats.held['walk-collision'],2)
  assert.equal(input.graph.stats.kept.walk,2)
  const blocked=fullMap(scene,{},{},(a,path)=>path.some(p=>p[0]===42)?null:probe(a,path))
  assert.equal(blocked.stats.held['walk-collision'],2)
  assert.equal(input.graph.at({...start,paid:true}).length,0)
  assert.equal(input.graph.at({...start,floor:'B'}).length,0)
})
test('one-way edge and unregistered gate never create a return or a bypass',()=>{
  const spans=[{...span,link:{kind:'walk',oneWay:true}},{...span,id:'b',link:{kind:'gate'}}]
  const g=fullMap({engine:{spans}}, {},{links:[]},probe)
  assert.equal(g.stats.held['gate-registration'],2)
  assert.equal(g.next(g.at(end)[0]).length,0)
  const arc=g.next(g.at(start)[0])[0]
  assert.equal(choices(g,{arc,s:1}).length,1)
})
test('no destination, annotated future, or requested mode affects the reported prefix',()=>{
  const a=Array.from({length:24},(_,i)=>sample(i))
  const b=a.map((r,i)=>({...r,expected:'stair',delta:i<12?r.delta:[-.6,0]}))
  const path=stream(input,a).path
  assert.ok(path.slice(-2).every(r=>!r.pending&&!r.event&&!r.paid))
  assert.deepEqual(path.slice(0,12),stream({...input,mode:'elevator',goal:'other'},b).path.slice(0,12))
})
test('missing sensor makes current branch explicitly pending and invalid time fails closed',()=>{
  const f=new Filter(input)
  assert.equal(f.step({...sample(0),pressure:null}).pending,true)
  assert.equal(f.step(sample(1)).pending,true)
  assert.throws(()=>f.step(sample(3)),/Nonconsecutive/)
})
test('all conditions use paired inputs except a distinct group of routes',()=>{
  const fixtures=['report','length','../approach_graph/lifts','../approach_graph/stairs','../approach_graph/other']
  let prefix
  for(const [i,name] of fixtures.entries()){
    const r=load(name)
    assert.equal(r.fieldVerified,false)
    assert.equal(r.synthetic,true)
    assert.equal(r.reports.length,80)
    const keys=r.reports.map(o=>[o.key,o.seq,o.seed,o.q.points].join('/'))
    assert.equal(new Set(keys).size,80)
    if(!i)prefix=keys
    else if(i===4)assert.ok(keys.every(x=>!prefix.includes(x)))
    else assert.deepEqual(keys,prefix)
    for(const {q} of r.reports){
      assert.equal(q.points,q.hit5+q.missed+q.absent+q.wrongXY+q.wrongFloor+q.both)
      assert.ok(q.hit3<=q.hit5&&q.all<=q.end5&&q.all<=q.complete&&q.correct5s<=q.vertical)
    }
  }
})
