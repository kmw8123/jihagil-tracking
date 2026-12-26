import {test} from 'node:test'
import assert from 'node:assert/strict'
import {corridorDistance, medoid} from './center.mjs'
import {graphAdapter} from '../map_filter/topology.mjs'
const pair=([a,b,x,z,X,Z])=>[[a,b,x,z,X,Z],[b,a,X,Z,x,z]]
const rows=[[1,2,0,0,10,0],[2,3,10,0,10,.2],[3,4,10,.2,0,.2],[5,6,0,0,10,0]].flatMap(pair)
const d=corridorDistance(rows)
const pos=(cell,along)=>({cell,along})
const same=(x,y)=>assert(Math.abs(x-y)<1e-7)
test('uses the along-edge distance in both directions',()=>{
  same(d(pos(0,2),pos(1,8)),0)
  same(d(pos(0,3),pos(0,6)),3)
  same(d(pos(2,.18),pos(3,.02)),0)
  same(d(pos(4,5),pos(1,2)),7.2)
})
test('does not cut through parallel corridors or a disconnected overlapping level',()=>{
  same(d(pos(0,0),pos(4,10)),20.2)
  assert.equal(d(pos(0,0),pos(6,0)),Infinity)
  assert.throws(()=>medoid([pos(0,0),pos(6,0)],pos(0,0),d))
})
test('chooses a proposal on the graph, not its centroid or the closest relative to the screen',()=>{
  const x=pos(0,0),y=pos(0,5),z=pos(4,10)
  const r=medoid([x,y,z],z,d)
  assert.equal(r.choice,y)
  same(r.width,20.2)
  const engine=graphAdapter(rows,[0,0])
  let state=engine.start()
  for(let i=0;i<27;i++){
    const next=engine.display(state,z,.3,0)
    assert(d(state,next)<=.750001)
    state=next
  }
  same(d(state,z),0)
  assert.equal(engine.display(state,y,0,0),state)
})
test('tie-breaking does not depend on a future command',()=>{
  const a=pos(0,0),b=pos(0,5)
  assert.equal(medoid([a,b],b,d).choice,b)
  assert.equal(medoid([a,b],pos(0,2.5),d).choice,a)
  assert.equal(medoid([b,b,a],a,d).choice,b)
})
test('rejects an invalid connection, stale index or empty panel',()=>{
  assert.throws(()=>corridorDistance(rows.slice(1)))
  assert.throws(()=>d(pos(0,15),pos(0,0)))
  assert.throws(()=>d(pos(4,0),pos(18,0)))
  assert.throws(()=>medoid([],pos(0,0),d))
})
