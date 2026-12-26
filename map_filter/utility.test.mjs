import {test} from 'node:test'
import assert from 'node:assert/strict'
import {choose} from './utility.mjs'
import {graphAdapter} from './topology.mjs'

const line=[[0,1,0,0,20,0],[1,0,20,0,0,0]]
const graph=x=>graphAdapter(line,[x,0])
const term=(x,weight)=>({state:graph(x).start(),weight})
test('visible utility is stationary on zero and bounded while walking',()=>{
 const a=graph(1),p=a.start()
 assert.equal(choose(a,p,[term(14,1)],0,0),p)
 assert.equal(choose(a,p,[term(14,1)],.25,0).point[0],1.75)
 assert.throws(()=>choose(a,p,[],.25,0))
})
test('reachable 5m mass dominates 3m, then ties use the mean distance',()=>{
 const a=graph(10),p=a.start()
 const winner=bank=>choose(a,p,bank,.25,0).point[0]
 // Two legal endpoints 9.25 and 10.75. Both can cover 7.5 at 5m,
 // only 10.75 can cover 15.25. A smaller 3m mass still wins on 5m.
 assert.equal(winner([term(7.5,.9),term(15.25,.1)]),10.75)
 assert.equal(winner([term(7.5,.9),term(12.5,.1)]),9.25)
 assert.equal(winner([term(9.5,.1),term(10.5,.9)]),10.5)
})
test('utility cannot display a point across an unconnected parallel passage',()=>{
 const edges=[...line,[2,3,0,1,20,1],[3,2,20,1,0,1]]
 const a=graphAdapter(edges,[1,0])
 const other=graphAdapter(edges,[2,1]).start()
 assert.equal(choose(a,a.start(),[{state:other,weight:1}],.2,0),null)
 const r=choose(a,a.start(),[{state:other,weight:.98},term(1.5,.02)],.2,0)
 assert.deepEqual(r.point,[1.5,0,0])
})
