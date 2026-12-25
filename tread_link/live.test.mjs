import {registered,search} from './live.mjs'
import test from 'node:test'
import assert from 'node:assert/strict'
function fixture(height,pairs=[]){
 return {data:{count:3,exceptions:pairs},cells:new Int16Array([0,0,0,0,1,0,height,0,2,0,0,0]),pitch:.15,
  step(i,x,z){return !z&&i+x>=0&&i+x<3?i+x:-1},floor(){return '1F'},blockers:new Set()}
}
const app={stationFloorLabel:(_,s)=>s}
test('only exact registered pairs in range and never their neighbours',()=>{
 const m=fixture(300,[[0,1]])
 assert(registered(m,0,1)&&registered(m,1,0))
 assert(!registered(m,1,2))
 assert(!registered(fixture(300),0,1))
 assert(registered(fixture(285),0,1))
 assert(registered(fixture(340,[[0,1]]),0,1))
 assert(!registered(fixture(341,[[0,1]]),0,1))
 assert.throws(()=>registered(fixture(310,[[0,2]]),0,1))
})
test('a registered link never overrides obstruction or a one-way restriction',()=>{
 const m=fixture(300,[[0,1]])
 assert.deepEqual(search(app,m,0,[.15,0],1,1),[1])
 m.blockers.add(1)
 assert.deepEqual(search(app,m,0,[.15,0],1,1),[])
 m.blockers.clear()
 m.step=()=>-1
 assert.deepEqual(search(app,m,0,[.15,0],1,1),[])
})
