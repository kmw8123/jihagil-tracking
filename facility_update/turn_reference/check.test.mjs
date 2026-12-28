import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {assess,cap,capture} from './measure.mjs'
import {reference} from './reference.mjs'

const from={point:[0,0,0],floor:'G',paid:false},to={point:[2,-1,0],floor:'B1',paid:false}
const link={kind:'stairs',id:'fixture',eligible:true,directionKnown:true,from,to}
const midpoint=[1,-.5,0],flight={id:link.id,a:from.point,b:to.point,t:.5}
const ref={point:midpoint,t:.5,link,length:Math.sqrt(5),floor:null,paid:false}
const q={point:midpoint,paid:false,flight}
function fixture(){
  const row={mode:'stairs',origin:from,events:[{kind:'stairs',link,sample:2}],
    truth:[from,null,to],counts:{stairs:1,elevator:0,frames:30},
    observations:[0,1,2].map(k=>({ms:k*500,delta:[k?1:0,0],pressure:1000*Math.exp(k*.5/8434.5)})),
    probe:r=>({point:r.point,crossings:0,paid:r.paid})}
  const engine={walk:p=>p},api={
    nearby:()=>({id:link.id,from,to,points:[from.point,to.point],link}),
    rideFrame({t}){
      const next=Math.min(1,t+1/30)
      const value=next>.99999?1:next
      return {p:[2*value,-value,0],t:value,done:value===1}
    },
    lengthOf:()=>Math.sqrt(5)
  }
  return {row,site:{api,engine}}
}
test('ceiling retains unlabeled frames as failures',()=>{
  const r=cap(8078,684)
  assert.equal(r.ceiling,7394)
  assert.equal(r.threshold,7675)
  assert.equal(r.deficit,281)
  assert.throws(()=>cap(4,5))
})
test('continuous reference is not a midpoint floor label or an edited original',()=>{
  const {row,site}=fixture()
  const before=JSON.stringify(row)
  const r=reference(row,site)
  assert.equal(r.timeline[1].floor,null)
  assert.ok(Math.abs(r.timeline[1].t-.5)<1e-8)
  assert.equal(JSON.stringify(row),before)
  row.observations[1].pressure-=.01
  assert.throws(()=>reference(row,site))
})
test('fail closed on unsupported exit or unregistered direction',()=>{
  const {row,site}=fixture()
  row.probe=p=>p.floor==='G'?{point:p.point,crossings:0,paid:p.paid}:null
  assert.throws(()=>reference(row,site))
  const two=fixture()
  two.row.events[0].link={...link,directionKnown:false}
  assert.throws(()=>reference(two.row,two.site))
})
test('spatial overlap alone cannot earn progress or resolve reversed travel',()=>{
  const s={}
  assess(s,q,ref)
  assess(s,{...q,pending:true},ref)
  assess(s,null,ref)
  assess(s,{...q,flight:null},ref)
  assess(s,{...q,flight:{...flight,a:to.point,b:from.point}},ref)
  assess(s,{...q,paid:true},ref)
  assess(s,{...q,flight:{...flight,t:.15}},ref)
  assert.equal(s.total,7)
  assert.equal(s.missing,2)
  assert.equal(s.matched,2)
  assert.equal(s.wrongDirectedFlight,1)
  assert.equal(s.horizontal5,5)
  assert.equal(s.joint,1)
})
test('unpublished hypothesis has no effect on the visible score',()=>{
  const input={map:{},grid:{flight:()=>flight},probe:()=>null,origin:from}
  for(const key of ['events','truth','mode','goal'])Object.defineProperty(input,key,{get(){throw Error('leak')}})
  const trace=capture(input,[{ms:0,pressure:1000,delta:[0,0]}],params=>{
    assert.deepEqual(Object.keys(params).sort(),['grid','map','origin','prior','probe'])
    return {t:{beam:[{level:'G',w:{i:0,point:midpoint,paid:-1}}]},step:s=>{
      assert.deepEqual(Object.keys(s).sort(),['delta','ms','pressure'])
      return {...from,pending:true}
    }}
  })
  assert.equal(trace.shown[0].flight,null)
  assert.equal(trace.lead[0].flight,flight)
})
test('published totals preserve the original denominator',()=>{
  const r=JSON.parse(readFileSync(new URL('result.json',import.meta.url)))
  assert.equal(r.total.walks,16);assert.equal(r.total.flights,36)
  assert.equal(r.original.hit5,3843)
  assert.equal(r.original.hit5+r.original.missed+r.original.wrongXY+r.original.wrongFloor+
    r.original.both+r.original.absent,r.strict.total)
  for(const g of [r.total,...Object.values(r.byMap)]){
    assert.equal(g.display.total,g.first.total+g.middle.total+g.last.total)
    assert.equal(g.entry.total,g.flights);assert.equal(g.exit.total,g.flights)
    assert.equal(g.display.total,g.leading.total)
    for(const m of [g.display,g.leading]){
      assert.equal(m.total,['missing','noFlight','wrongDirectedFlight','fareMismatch','matched'].reduce((s,k)=>s+(m[k]??0),0))
      assert.ok((m.joint??0)<=(m.matched??0))
    }
  }
})
