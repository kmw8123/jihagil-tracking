import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {offer,corners,turn} from './model.mjs'
import {withStairs} from '../approach_graph/measure.mjs'
const prior={speed_log:.1,angle_rad:.25}
const a={id:0,point:[0,0,0],floor:1,paid:false}
const b={...a,id:1,point:[4,0,0]},c={...a,id:2,point:[4,0,4]}
const u={id:0,a,b,axis:[1,0],len:4,kind:'walk'},v={id:1,a:b,b:c,axis:[0,1],len:4,kind:'walk'}
const graph={at:()=>[a],next:n=>n===b?[v]:n===a?[u]:[]}
const p={point:[3.7,0,0],floor:1,paid:false,arc:u,s:3.7,since:3.7,cost:0}
test('no extra velocity for straight travel or a fare boundary',()=>{
  assert.equal(offer(u,.5,.1,prior),undefined)
  for(const kind of ['gate','elevator','stairs'])assert.equal(offer({kind},.6,.45,prior),undefined)
  const q=offer(u,.6,.45,prior)
  assert.ok(q.length<.6&&q.penalty>0)
})
test('turn requires a level corner and sufficient remaining displacement',()=>{
  const get=(props,d=[0,.6],edge=v)=>corners({next:()=>[edge]},{...p,...props},d,prior)
  assert.equal(get({})[0].only,v)
  for(const m of [{s:1},{floor:2},{paid:true},{cross:{}},{arrival:{}},{lift:{}},{arc:{...u,kind:'gate'}}])
    assert.equal(get(m).length,0)
  for(const delta of [[.5,.5],[0,-.6],[0,1.4],[0,.01]])assert.equal(get({},delta).length,0)
  for(const edge of [{...v,kind:'gate'},{...v,b:{...c,floor:2}},{...v,b:{...c,paid:true}}])
    assert.equal(get({},undefined,edge).length,0)
})
test('the unmodified straight execution stays identical',()=>{
  const input={origin:a,graph,prior},original=withStairs(input),updated=turn(input)
  for(let i=0;i<7;i++){
    const obs={ms:500*i,delta:[.5,0],pressure:1000}
    assert.deepEqual(original.step(obs),updated.step(obs))
  }
})
test('new conditions preserve every paired original denominator',()=>{
  for(const file of ['paired','additional']){
    const d=JSON.parse(readFileSync(new URL(file+'.json',import.meta.url)))
    assert.equal(d.pairedOriginal,true)
    assert.equal(d.fieldVerified,false)
    for(const r of Object.values(d.summary))for(const k of ['either','turn']){
      const q=r[k]
      assert.equal(q.hit5,r.original.hit5+q.gained-q.lost)
      assert.equal(q.points,q.hit5+q.missed+q.absent+q.wrongXY+q.wrongFloor+q.both)
      assert.equal(q.absent,r.original.absent)
      assert.equal(q.points,r.original.points)
    }
  }
})
