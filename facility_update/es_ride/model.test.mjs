import assert from 'node:assert/strict'
import test from 'node:test'
import {readFileSync} from 'node:fs'
import {coast} from './model.mjs'

const origin={floor:'G',point:[0,0,0],paid:false}
const lane={id:1,kind:'escalator',from:{...origin,axis:[1,0],point:[5,0,0]},
  to:{floor:'B1',point:[18,-4,0],axis:[1,0],paid:false}}
const prior={angle_rad:.25,speed_log:.1}
const open=(a,path)=>({point:path.at(-1),paid:a.paid,crossings:0})
function samples(heights=[0,.2,.6,1.3,2.4,3.1,4,4,4,4],dx=.5){
  const rows=[]
  const push=(d,h)=>rows.push({delta:[d,0],pressure:1000*Math.exp(h/8434.5),ms:rows.length*500})
  for(let i=0;i<10;i++)push(.5,0)
  for(const h of heights)push(0,h)
  for(let i=0;i<5;i++)push(dx,4)
  return rows
}
const check=(rows,all=[lane],probe=open)=>coast(origin,rows,prior,probe,[lane],all)
test('resumed walking is needed and previously emitted results are final',()=>{
  const obs=samples()
  const hit=check(obs)
  assert.equal(hit.ms,10500)
  assert.equal(hit.floor,'B1')
  assert.deepEqual(hit.point,[19,-4,0])
  assert.equal(check(obs.slice(0,21)),null)
  assert.deepEqual(check(obs.slice(0,22)),hit)
  assert.equal(check(samples(undefined,0)),null)
})
test('parallel stair, wrong direction, an obstruction and a gate all block recovery',()=>{
  assert.equal(check(samples(),[lane,{...lane,id:2,kind:'stairs'}]),null)
  assert.equal(check(samples(undefined,-.5)),null)
  assert.equal(check(samples(),[lane],()=>null),null)
  assert.equal(check(samples(),[lane],(o,p)=>({...open(o,p),crossings:1})),null)
})
test('constant and transient pressure, missing samples, reversal and timing',()=>{
  for(const changes of [[0,0,0,0],[0,4,0,0,0],[0,2,1,3,4,4,4,4],
      [0,1,NaN,2,3,4,4,4,4],[0,1,2,3,4]])assert.equal(check(samples(changes)),null)
  const obs=samples()
  obs[3].ms++
  assert.equal(check(obs),null)
})
test('all application directions include the missed exit step, not only the easier version',()=>{
  const r=JSON.parse(readFileSync(new URL('./result.json',import.meta.url)))
  assert.equal(r.uniquePrefixes,3)
  assert.equal(r.fieldVerified,false)
  for(const data of Object.values(r.profiles)){
    assert.equal(data.still.target,12)
    assert.equal(data.still.others,36)
    assert.ok(data.shifted.noSurface>0)
    for(const m of Object.values(data)){
      assert.equal(m.target,m.early+m.wrong+m.late+m.missing+m.onTime)
      assert.ok(m.hit3<=m.hit5&&m.hit5<=m.onTime)
    }
  }
})
