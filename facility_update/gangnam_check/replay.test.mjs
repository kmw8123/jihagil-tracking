import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {synthetic} from './controls.mjs'
const read=file=>JSON.parse(readFileSync(new URL(file,import.meta.url)))
const {routes:r,facilities:{stairs:s,escalator:e},operationPromotions,independentFieldWalks}=read('summary.json')
const a=read('controls.json')

test('all registered between-floor terminals, axes and action tests',()=>{
  assert.equal(s.registered-s.sameFloor,22)
  assert.equal(e.registered-e.sameFloor,44)
  assert.equal(s.axial,8)
  assert.equal(e.axial,44)
  for(const [kind,f] of [['stairs',s],['escalator',e]]){
    assert.equal(f.kept,f.registered-f.sameFloor)
    for(const k of ['supported','exact','sign','mouths'])assert.equal(f[k],f.kept)
    assert.equal(a.axes[kind],2*f.kept)
    assert.deepEqual(f.held,{})
  }
})
test('physical crossings, animation and 4 boarding targets per exit',()=>{
  assert.deepEqual(r.held,{})
  for(const k of ['requested','planned','completed','normalOnly','gate'])assert.equal(r[k],12*4)
  assert.equal(a.gateChanges,r.events.gate)
  assert.equal(a.walks,a.gateChanges)
  assert.equal(a.floorChanges+a.sameLevelLandings,r.events.stairs+r.events.escalator)
  assert.equal(a.walkFrames,r.steps)
  assert.equal(r.events.elevator,undefined)
  assert.ok(r.maxDoor<=.13&&r.maxSeam<=.021)
  assert.deepEqual(r.patterns,{stairs:16,'escalator+stairs':24,escalator:8})
})
test('reproducible synthetic input, separate truth, no operational promotions',()=>{
  assert.equal(a.relabeledEqual,a.walks)
  assert.ok(a.samples>a.inside&&a.inside>0)
  assert.equal(operationPromotions+independentFieldWalks+r.beforeEligible+s.eligible+e.eligible,0)
  const first={sec:0,point:[0,0,0],kind:'walk',floor:'x',paid:'outside'}
  const next={...first,sec:1/6+.001,point:[.25,1,0],floor:'y',paid:'inside',kind:'stairs'}
  const {obs,labels}=synthetic([first,next])
  assert.equal(obs.length,3)
  assert.deepEqual(obs[1],{ms:500,dX:0,dZ:0,hPa:1000})
  assert.equal(obs[2].dX,.25)
  assert.ok(obs[2].hPa<1000)
  assert.deepEqual(Object.keys(obs[2]),['ms','dX','dZ','hPa'])
  assert.equal(labels[2].inside,true)
  assert.throws(()=>synthetic([{...first,sec:1}]))
})
