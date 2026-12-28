import test from 'node:test'
import assert from 'node:assert/strict'
import {position,change,Early} from './model.mjs'

const f={point:[0,0,0],floor:'B2',paid:true}
const a={...f,point:[6,0,0]}
const b={...f,point:[12,4,0],floor:'B1'}
const l={from:a,to:b,eligible:true,directionKnown:true,kind:'stairs',physicalId:'s'}
const prior={angle_rad:.25,speed_log:.10}
function trial({walk=true,top=4}={}){
  return Array.from({length:41},(_,i)=>({
    ms:i*500,delta:[i===0?0:i<=12?.5:i<=32&&walk?.3:0,0],
    pressure:1000*Math.exp(-Math.min(top,Math.max(0,(i-12)*.2))/8434.5)
  }))
}
const probe=(start,path)=>({point:path.at(-1),points:path,paid:true,crossings:0,hits:[]})
const observe=(links=[l],rows=trial().slice(0,34),p=probe)=>position({links},f,prior,p,rows,[])

test('Height change is observed only after it levels off',()=>{
  const x=trial()
  assert(!observe([l],x.slice(0,33)))
  assert.deepEqual(observe(),b)
  assert(!observe([l],trial({top:3.1})))
  assert(!observe([l],x.map((r,i)=>i===13?{...r,pressure:null}:r)))
  assert(!observe([l],x.map(r=>({...r,pressure:1e6/r.pressure}))))
  assert(!change(x.map(r=>({...r,pressure:1000}))))
})
test('Do not bypass the approach, landing, paid boundary or ambiguous facility',()=>{
  assert(!observe([l],undefined,(s,p)=>s===f?null:probe(s,p)))
  assert(!observe([l],undefined,(s,p)=>s===f?probe(s,p):null))
  assert(!observe([l],undefined,(s,p)=>({...probe(s,p),paid:false})))
  assert(!observe([l,{...l,eligible:false}]))
  assert(!observe([l,{...l,to:{...b,floor:'1F'}}]))
  assert(!observe([{...l,directionKnown:false}]))
})
test('Stationary vertical transport needs a longer plateau',()=>{
  const x=trial({walk:false}),lift={...l,kind:'elevator'}
  assert(!observe([lift],x.slice(0,34)))
  assert.deepEqual(observe([lift],x.slice(0,37)),b)
  assert(!observe([l],x))
})
test('A real prefix yields the same visible positions, with no fabricated event',()=>{
  function replay(x){
    const m=new Early({links:[l]},f,prior,probe)
    return x.map(q=>m.step(q))
  }
  const x=trial()
  const y=replay(x)
  assert.equal(y[32].pending,true)
  assert.equal(y[33].earlyFix,true)
  assert(!y[33].event)
  assert.equal(y[33].floor,'B1')
  for(const i of [24,33,34,37])assert.deepEqual(replay(x.slice(0,i)),y.slice(0,i))
})
