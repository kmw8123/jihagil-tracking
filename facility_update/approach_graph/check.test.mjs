import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {proximity,approach,disembark,travel} from '../corridor_graph/model.mjs'
const flat=(x,floor=1,paid=false,y=0)=>({point:[x,y,0],floor,paid})
const a=flat(0),b=flat(5),c=flat(8,2,false,3)
const e={a,b,kind:'walk',len:5,axis:[1,0]}
const to={...c,point:[5,3,0]}
const l={a:b,b:to,kind:'elevator',link:{to,eligible:true,directionKnown:true}}
const stair={a:b,b:c,kind:'stairs',len:3,axis:[1,0],link:{eligible:true,directionKnown:true}}
const graph={next:n=>n===b?[l,stair]:[]}
const p={...flat(4.8),arc:e,s:4.8,cost:0,since:6,speedSD:.1}
const prior={speed_log:.1,angle_rad:.25}
test('lift at a legal approach needs pressure and the correct direction',()=>{
  assert.equal(proximity(graph,p,[0,0,.5])[0].l,l)
  for(const h of [[0,0,.1],[0,0,-.6],[.1]])assert.deepEqual(proximity(graph,p,h),[])
  for(const mod of [{s:2},{paid:true},{floor:2},{cross:{}},{arrival:{}},{lift:{}},{arc:stair}]){
    assert.deepEqual(proximity(graph,{...p,...mod},[0,0,.5]),[])
  }
})
test('departure still requires a known, supported destination, zone and height',()=>{
  const waiting={...p,lift:{e:l,count:4,h:3.1}}
  const u=disembark(waiting,[2.7,3])
  assert.equal(u.arrival,l.link)
  assert.equal(u.floor,2)
  assert.ok(!u.queue)
  for(const v of [{count:2},{h:2.3},{e:{...l,link:{eligible:true}}}])
    assert.equal(disembark({...waiting,lift:{...waiting.lift,...v}},[3]),undefined)
  assert.equal(disembark({...waiting,paid:true},[3]),undefined)
})
test('stairs require compatible slope, entry zone, movement and pressure',()=>{
  const run=(m,h,d)=>approach(graph,{...p,...m},[0,0,h],d,prior)
  assert.equal(run({},.45,[.55,0])[0].only,stair)
  for(const m of [{paid:true},{floor:2},{cross:{}},{arrival:{}},{s:1}])
    assert.equal(run(m,.45,[.55,0]).length,0)
  for(const [dy,d] of [[-.5,[.5,0]],[.5,[-.5,0]],[.5,[0,.5]],[.01,[.5,0]],[1,[.4,0]]])
    assert.equal(run({},dy,d).length,0)
})
test('crossing and returning through the same bank cancels an unconfirmed event',()=>{
  const x=flat(1,1,true)
  const gate={kind:'gate',a,b:x,len:1,link:{bankIndex:2,from:a}}
  const inGate=travel({...p,paid:false},gate,.4,.2)
  assert.equal(inGate.paid,true)
  assert.ok(inGate.cross)
  const back={...gate,a:x,b:a,link:{bankIndex:2,from:x}}
  assert.equal(travel(inGate,back,.4,.2).cross,null)
  assert.equal(travel(inGate,{...back,link:{bankIndex:3,from:x}},.4,.2),undefined)
})
test('every offset run is actually modified, all negative controls are accounted for',()=>{
  const r=JSON.parse(readFileSync(new URL('offset.json',import.meta.url)))
  assert.equal(r.reports.length,32)
  assert.equal(r.negative.length,96)
  assert.equal(r.reports.reduce((s,r)=>s+r.q.points,0),18868)
  for(const x of r.reports)assert.ok(x.changed>0&&x.blocks>0&&!x.held)
  for(const x of r.negative)assert.ok(!x.unsupported)
  assert.equal(new Set(r.negative.map(r=>[r.key,r.seq,r.seed,r.kind].join('/'))).size,96)
})
