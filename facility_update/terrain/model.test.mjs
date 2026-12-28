import assert from 'node:assert/strict'
import test from 'node:test'
import {terrain,walkGrid,recogniseGate} from './model.mjs'
import {prior} from '../floor_bank/experiment.mjs'
import {read,stream} from './measure.mjs'
const pt=(floor,y)=>({floor,paid:false,point:[0,y,0]})
const base=pt('1F',0)
const lift={kind:'elevator',from:base,to:pt('2F',3),eligible:true,directionKnown:true,directionId:'up'}
const grid={
  pitch:.15,walk:w=>w,xyz:i=>[0,i*3,0],level:i=>i?'2F':'1F',
  nearest:p=>Math.round(p[1]/3)
}
const map={pinned:true,scene:true,links:[lift]}
const probe=a=>({point:a.point,crossings:0,paid:a.paid})
function follow(series,s=map,probeFn=probe){
  const observations=series.map((y,i)=>({ms:i*500,delta:[0,0],pressure:y==null?null:1000*Math.exp(-y/8434.5)}))
  return stream({observations,grid,map:s,probe:probeFn,origin:base}).path
}

test('Pressure must agree with a reachable unique permitted lift, direction and landing',()=>{
  const a=[0,0,0,0,.5,1,1.5,2,2.5,3,3,3,3,3]
  const full=follow(a)
  assert.equal(full.filter(r=>r.event).length,1)
  assert.equal(full.at(-1).floor,'2F')
  assert.ok(full.slice(0,11).every(r=>!r.event))
  for(let n=1;n<=a.length;n++)assert.deepEqual(follow(a.slice(0,n)),full.slice(0,n))
  const alt={...lift,kind:'escalator',directionId:'other'}
  for(const t of [follow(a,{...map,links:[lift,alt]}),follow(a,{...map,links:[{...lift,eligible:false}]}),
     follow(a,map,()=>null),follow(a.map(y=>-y)),follow(a.map(y=>y>1?null:y)),follow([0,0,0,.7,1.5,.5,0])]){
    assert.ok(t.every(r=>r.floor==='1F'&&!r.event))
    assert.equal(t.at(-1).pending,true)
  }
})
test('A forbidden slide cannot turn into a step and invalid observations cannot restore a pose',()=>{
  const w={i:0,point:[0,0,0],paid:-1}
  assert.equal(walkGrid(grid,w,{dx:.3,dz:0,d:.3}),null)
  assert.equal(walkGrid({...grid,walk:p=>({...p,point:[.15,1,0]})},w,{dx:.15,dz:0,d:.15}),null)
  assert.ok(follow([0,null,0]).at(-1).pending)
  const T=terrain(grid)
  assert.throws(()=>new T({...map,scene:false},base,prior,probe))
  const m=new T(map,base,prior,probe)
  assert.throws(()=>m.step({ms:501,pressure:1000,delta:[0,0]}))
})

test('An index never authorizes a missing, reversed or overlapping physical crossing',()=>{
  const a={i:0,point:[0,0,0],paid:-1},b={...a,paid:2}
  const g={...lift,kind:'gate',to:{...base,paid:true},bankId:'bank',bankIndex:2}
  const positive=()=>({paid:true,hits:[{bankId:'bank'}]})
  const check=(links,p=positive)=>recogniseGate(grid,{links},p,a,b)
  assert.equal(check([g]),g)
  for(const item of [check([g],()=>null),check([g,g]),check([{...g,bankIndex:0}]),
       check([{...g,from:g.to,to:g.from}]),check([g],()=>({paid:true,hits:[{},{}]}))])
    assert.equal(item,null)
})
test('Exactly the end-position failures are covered by the clean replays',()=>{
  const summary=read('summary.json')
  const expected=[],index=summary.keys.indexOf('end5_new')
  assert.ok(index>=0)
  for(const [station,table] of Object.entries(summary.stations)){
    for(const mode of ['normal','elevator']){
      if(table['clean_'+mode]?.[index]===0)expected.push(station+'_'+mode)
    }
  }
  assert.equal(expected.length,13)
  assert.deepEqual(Object.keys(read('failures.json')).sort(),expected.sort())
})

test('Aggregate denominators, missing points and matched controls',()=>{
  const d=read('summary.json'),b=read('../surface_set/result.json')
  assert.equal(Object.keys(d.stations).length,99)
  assert.equal(d.seedEnd-d.seedStart+1,194)
  for(const [mode,delta] of Object.entries(d.deltas)){
    const l=d.totals[mode+'_old'],r=d.totals[mode+'_new']
    assert.equal(l.points,r.points)
    assert.equal(r.hit5-l.hit5,delta.gained-delta.lost)
    assert.equal(l.points+l.noCabinReference,b.models.Consensus[mode.split('_')[1]].ticks.total)
    for(const row of [l,r]){
      assert.equal(row.points,row.hit5+row.missed+row.wrongXY+row.wrongFloor+row.both)
      assert.ok(row.fullEnd<=row.gateEnd && row.gateEnd<=row.end5 && row.hit3<=row.hit5)
    }
    for(let j=0;j<d.keys.length;j++){
      const key=d.keys[j]
      const x=key.endsWith('_new')?r:l
      const sum=Object.values(d.stations).reduce((a,s)=>a+(s[mode]?.[j]??0),0)
      assert.equal(sum,x[key.slice(0,-4)])
    }
  }
})
