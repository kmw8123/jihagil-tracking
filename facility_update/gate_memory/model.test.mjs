import test from 'node:test'
import assert from 'node:assert/strict'
import {trial,reconsider,nearby} from './model.mjs'
import {history} from '../lift_history/model.mjs'
import {load} from '../gate_timing/audit.mjs'
import {merge as mergeTurn} from '../gate_turn/merge.mjs'

const a={id:1,floor:0,paid:false,point:[0,0,0]},b={...a,id:2,point:[4,0,0]}
const c={...b,id:3,point:[4,0,5],paid:true}
const walk={id:0,axis:[1,0],len:4,kind:'walk',a,b}
const link={kind:'gate',eligible:true,directionKnown:true,bankIndex:0,from:{...b,axis:[0,1]},to:c,center:[4,0,2.5],directionId:'gate'}
const crossing={id:1,axis:[0,1],len:5,kind:'gate',link,a:b,b:c}
const graph={at:()=>[a],next:n=>n===a?[walk]:n===b?[crossing]:[]}
const p={floor:0,paid:false,arc:walk,s:3.4,since:60,cost:0,point:[3.4,0,0],speedSD:.1,queue:[],key:''}
const prior={angle_rad:.25,speed_log:.1}
const trail=(entries,n=6)=>Array.from({length:n},(_,i)=>({entries:i?[]:entries,delta:[.55,0]}))
const records=nearby(graph,[p])
test('history creates one registered near-side option and never emits a pass',()=>{
  assert.equal(records.length,1)
  const [x]=reconsider(p,[0,.6],prior,trail(records))
  assert.equal(x.node,b)
  assert.equal(x.only,crossing)
  assert.equal(x.paid,false)
  assert.deepEqual(x.queue,[])
  assert.ok(x.cost>=2)
})
test('competing entrances, other floors, membership changes and known crossings are not reassigned',()=>{
  const other={...records[0],l:{...crossing,id:2}}
  assert.equal(reconsider(p,[0,.6],prior,trail([...records,other])).length,0)
  for(const q of [{floor:1},{paid:true},{key:'a'},{cross:{}},{lift:{}},{arrival:{}},{queue:[link]}])
    assert.equal(reconsider({...p,...q},[0,.6],prior,trail(records)).length,0)
})
test('no direction change, too little history, excessive error and reversal are rejected',()=>{
  for(const d of [[0,0],[.6,0],[0,-.6],[.4,.35]])
    assert.equal(reconsider(p,d,prior,trail(records)).length,0)
  for(const n of [1,2,16])assert.equal(reconsider(p,[0,.6],prior,trail(records,n)).length,0)
  const h=trail(records)
  h[3].delta=[-.55,0]
  assert.equal(reconsider(p,[0,.6],prior,h).length,0)
})
test('invalid entrances or a distant alternative cannot persist',()=>{
  for(const q of [{s:2},{node:b,arc:null},{arrival:{}},{cost:7},{cross:{}}])
    assert.equal(nearby(graph,[{...p,...q}]).length,0)
  assert.equal(nearby({next:()=>[{...crossing,link:{...link,eligible:false}}]},[p]).length,0)
})
test('full steps preserve the prefix, and a stop clears all previous proposals',()=>{
  const input={graph,prior,origin:a}
  const f=trial(input),s=history(input)
  for(let i=0;i<10;i++){
    const obs={ms:i*500,pressure:1000,delta:i<6?[.6,0]:[0,0]}
    assert.deepEqual(f.step(obs),s.step(obs))
  }
  f.step({ms:5000,pressure:1000,delta:[0,.6]})
  assert.equal(f.remembered,0)
})
test('immediate entrance control reproduces its totals independently of memory',()=>{
  assert.deepEqual(mergeTurn(),load('../gate_turn/summary.json'))
})
