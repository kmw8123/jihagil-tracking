import {test} from 'node:test'
import assert from 'node:assert/strict'
import {shortSurface} from './base-adapter.mjs'

function create(){
 let p=[0,0,0],paid=false
 return {id:'surface',floor:'B1',get point(){return p},get paid(){return paid},
   move(dx,dz){
     if(p[2]+dz>.4)return false
     p=[p[0]+dx,0,p[2]+dz]
     if(p[0]>.3)paid=true
     return true
   }}
}
test('branch copies are isolated and preserve past fare events',()=>{
 const g=shortSurface(create),a=g.start()
 const b=g.advance(a,.4,0)
 const c=g.advance(b,-.2,0)
 const d=g.advance(c,0,.25)
 const e=g.advance(c,0,.45)
 assert.deepEqual(d.point,[.2,0,.25])
 assert.deepEqual(e.point,[.2,0,0])
 assert.equal(d.paid,true)
 assert.equal(e.paid,true)
 assert.equal(g.clones,1)
 assert.deepEqual(a.point,[0,0,0])
 assert.equal(a.paid,false)
 assert.equal(a.level,-1)
 const shown=g.display(a,b,.1,0)
 assert.deepEqual(shown.point,[.1,0,0])
 assert.equal(shown.paid,false)
 assert.throws(()=>g.display(a,b,.1,0))
})
test('station session has a single start and eight-second limit',()=>{
 const g=shortSurface(create)
 let p=g.start()
 assert.throws(()=>g.start())
 for(let i=0;i<32;i++)p=g.display(p,p,0,0)
 assert.throws(()=>g.display(p,p,0,0))
})
