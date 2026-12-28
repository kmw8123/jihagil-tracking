import test from 'node:test'
import assert from 'node:assert/strict'
import {path,locate,walk,median,follow,display} from './model.mjs'
import {load} from './run.mjs'
import {merge} from './merge.mjs'
function room(){
  const node=(id,x,z)=>({id,floor:1,paid:false,point:[x,0,z]})
  const a=node(0,0,0),b=node(1,4,0),c=node(2,4,4),d=node(3,0,4)
  const span=(id,u,v,axis)=>({id,a:u,b:v,kind:'walk',len:4,axis})
  const ab=span(0,a,b,[1,0]),bc=span(1,b,c,[0,1]),cd=span(2,c,d,[-1,0])
  const ba=span(3,b,a,[-1,0])
  ab.back=ba;ba.back=ab
  const graph={next:p=>[ab,bc,cd,ba].filter(e=>e.a===p)}
  const q=(e,s)=>locate({paid:false,floor:1,key:'start',cost:0},e,s)
  return {q,ab,bc,cd,ba,graph}
}
test('a short walk around a right-angle corner stays on the graph',()=>{
  const {q,ab,bc,graph}=room(),a=q(ab,3),b=q(bc,2)
  const r=path(graph,a,b)
  assert.equal(r.d,3)
  assert.deepEqual(walk(a,r,1).point,[4,0,0])
  assert.deepEqual(walk(a,r,1.25).point,[4,0,.25])
  assert.equal(path(graph,a,b,2.99),undefined)
  assert.equal(path(graph,b,a),undefined)
  assert.equal(path(graph,q(ab,3),q(ab,1)).d,2)
  assert.equal(path(graph,q(ab,0),q(ab,0)).d,0)
})
test('an unsupported shortcut, fare or stair is never a walking interpolation',()=>{
  const {q,ab,bc,cd,graph}=room(),a=q(ab,.5),b=q(cd,3.5)
  assert.equal(path(graph,a,b),undefined)
  assert.equal(follow(graph,a,b),b)
  assert.equal(path(graph,a,b,12).d,11)
  for(const kind of ['stairs','gate','elevator']){
    bc.kind=kind
    assert.equal(path(graph,a,b,12),undefined)
  }
  bc.kind='walk'
  for(const patch of [{paid:true},{floor:2},{key:'gate'},{arrival:{}},{cross:{}},{lift:{}}])
    assert.equal(path(graph,a,{...b,...patch},12),undefined)
})
test('median requires support on the same walk, including reverse orientation',()=>{
  const {q,ab,bc,ba}=room(),a=q(ab,1),b=q(ab,2),z=q(ba,1)
  assert.equal(median([a,b,z]).s,2)
  assert.equal(median([a,b,z,q(bc,2)]),a)
  assert.equal(median([a,b,{...z,paid:true}]),a)
  assert.equal(median([a,q(ab,3.9)]),a)
})
test('no ghost position on pending frames and no event substitution',()=>{
  const {q,ab,bc,graph}=room()
  const a=q(ab,1),b=q(bc,1),d=display(graph)
  const view=p=>({point:p.point,ms:500,paid:false,floor:1,pending:false,event:{kind:'test'}})
  const x=view(a),y=view(b)
  d(x,[a])
  const first=d(y,[b])
  assert.equal(first.limited.event,y.event)
  assert.deepEqual(first.limited.point,[2.49,0,0])
  const pause={ms:1000,pending:true,event:null}
  assert.ok(Object.values(d(pause,[])).every(t=>t===pause))
  assert.deepEqual(d(y,[b]).limited,y)
  assert.deepEqual(y.point,b.point)
})
test('all 12 shards preserve positions, missing points and original direction metrics',()=>{
  for(const tag of ['base','fresh']){
    const d=merge(tag)
    assert.deepEqual(load(tag+'-summary.json'),d)
    assert.equal(d.fieldVerified,false)
    for(const pos of ['centre','side']){
      const group=d.all[pos]
      assert.equal(group.original.total.points,171076)
      assert.equal(group.original.total.runs,281)
      assert.equal(group.original.total.rides,645)
      assert.ok(group.all.jumps.pairs>0)
    }
    if(tag==='base')for(const [field,n] of [['wrongXY',561],['displayed',9035]])
      assert.equal(d.all.centre.recovered.ticks[field]+d.all.side.recovered.ticks[field],n)
  }
})
