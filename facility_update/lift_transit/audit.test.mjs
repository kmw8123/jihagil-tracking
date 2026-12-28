import assert from 'node:assert/strict'
import test from 'node:test'
import {readFileSync} from 'node:fs'
import {riding} from './model.mjs'
const level=(y,floor)=>({point:[1,y,0],paid:true,floor})
const e={kind:'elevator',a:level(0,1),b:level(-4,0),link:{directionId:'v1',directionKnown:true,eligible:true}}
const x={ms:2000,pressure:1013,delta:[0,0]}
const a={...e.a,lift:{e,count:3},cost:0}
const f={beam:[a],h:[-.4,-1.]}
test('a tentative ride cannot change floor, fare, arrival history or source state',()=>{
  const prev=JSON.stringify(f)
  const v=riding(f,x)
  assert.deepEqual(v.point,[1,-1,0])
  assert.equal(v.ascending,false)
  assert.equal(v.floor,null)
  assert.equal(v.event,null)
  assert.equal(v.paid,true)
  assert.equal(JSON.stringify(f),prev)
})
test('short, reversed, stationary, near-landing or uncorroborated evidence fails closed',()=>{
  for(const h of [[-.2,-.3],[-1.1,-1],[-1,-1],[-3,-3.8],[-1],[]])
    assert.equal(riding({...f,h},x),null)
  for(const obs of [{...x,pressure:null},{...x,delta:[.02,0]}])assert.equal(riding(f,obs),null)
  for(const alt of [{...a,lift:{e,count:1}},{...a,paid:false},{...a,lift:{e:{...e,link:{...e.link,eligible:false}},count:3}}])
    assert.equal(riding({...f,beam:[alt]},x),null)
  assert.equal(riding({...f,beam:[a,{...a,lift:null}]},x),null)
})
test('each unchanged position output and each simulated wait included',()=>{
  let n=0,entries=0
  for(let i=0;i<6;i++){
    const read=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)))
    const previous=read('../direction_audit/batch'+i+'.json')
    const d=read('check'+i+'.json')
    assert.equal(d.part,i)
    assert.equal(d.fieldVerified,false)
    for(const [key,v] of Object.entries(d.results))for(const k of ['centre','side']){
      const q=v[k],r=previous.groups[key][k].after.total
      for(const f of ['hit3','hit5','runs','points','missed','absent'])assert.equal(q[f],r[f])
      assert.equal(q.correct+q.away+q.invalid,q.issued)
      assert.ok(q.tripsCorrect<=q.tripsShown&&q.tripsShown<=q.rides)
      if(key.endsWith('elevator')){
        n+=q.absent;entries+=q.rides
        for(const name of ['still','pulse','rise','fall'])assert.equal(q.checks[name].attempts,q.rides)
      }
    }
  }
  assert.equal(entries,904)
  assert.equal(n,8136)
})
