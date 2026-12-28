import assert from 'node:assert/strict'
import {test} from 'node:test'
import {scene,evaluate} from './scenes.mjs'

const from={point:[0,0,0],floor:'B1',paid:true}
const to={point:[12,-5,0],floor:'B2',paid:true}
const link={from,to}
const cfg={open:p=>({point:p.point,paid:()=>p.paid,walk:(_,q)=>q})}
test('a wall or a one-way move prevents an assumed extension',()=>{
  assert.equal(scene({open:p=>({point:p.point,paid:()=>true,walk:()=>null})},link,'straight').excluded,'exit')
  assert.equal(scene({open:p=>({point:p.point,paid:()=>true,walk:(a,q)=>a[0]>=q[0]?q:null})},link,'through').excluded,'approach')
  const t=scene(cfg,link,'through')
  assert(Math.abs(t.start.point[0]+2.4)<1e-8)
  assert.equal(t.finish,26000)
  assert.deepEqual(t.label(t.finish).point,to.point)
  assert.equal(t.label(t.finish-1),null)
  assert(Math.abs(t.label(t.finish+3000).point[0]-15.6)<1e-6)
  for(const n of ['left','right']){
    const x=scene(cfg,link,n)
    assert(Math.abs(x.label(x.finish+3500).point[2]-(n==='left'?-3.6:3.6))<1e-6)
  }
})
test('missing and premature cannot pass just because the final point looks correct',()=>{
  const t=scene(cfg,link,'straight')
  const n=t.input.events.at(-1).untilNs/1e6-500
  const point=t.label(n).point
  const q={status:'mapped',floor:'B2',point,ms:n}
  const early={...q,transition:'stairs',ms:t.finish-500}
  const score=evaluate(t,[early,q])
  assert.equal(score.early,1)
  assert.equal(score.hit,0)
  assert.equal(score.missed,score.stamps-1)
  const absent=evaluate(t,[])
  assert.equal(absent.missed,absent.stamps)
  assert.equal(absent.hit,0)
  assert.equal(evaluate(scene(cfg,link,'nearBack'),[early]).wrong,1)
})
