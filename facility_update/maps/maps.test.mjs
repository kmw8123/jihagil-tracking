import test from 'node:test'
import assert from 'node:assert/strict'
import {zones,liftHolds} from './pc.mjs'
import {gatePair,endpoint,link,station} from './shared.mjs'

function line(){
  const links=new Int32Array(5*4).fill(-1)
  for(let i=0;i<4;i++){links[4*i]=i+1;links[(i+1)*4+1]=i}
  return {data:{count:5},links,fare:new Uint8Array(5*4)}
}
test('Gate-edge sample does not label through a fare cut, even when only one side flags it',()=>{
  for(const edge of [4,9]){
    const g=line();g.fare[edge]=1
    const paid=zones(g,[[1,false],[2,true]])
    assert.deepEqual([0,1,2,3,4].map(paid),[false,false,true,true,true])
    assert.equal(paid(-1),null)
  }
})
test('Conflicting paid and unpaid approaches are unresolved; unseeded strips stay empty',()=>{
  const g=line();g.fare[8]=1
  const paid=zones(g,[[0,true],[1,false]])
  assert.deepEqual([0,1,2,3,4].map(paid),[null,null,null,null,null])
})
test('Nonreciprocal grid joins do not propagate fare',()=>{
  const g=line();g.links[9]=-1
  const paid=zones(g,[[0,false],[4,true]])
  assert.equal(paid(1),false)
  assert.equal(paid(2),true)
})
test('Gate direction is endpoint order; no permission is inferred for a missing reverse',()=>{
  const meta={id:'g',physicalId:'g',provenance:'test'}
  const a=endpoint([0,0,0],'G',false),b=endpoint([3,0,4],'G',true)
  const [one]=gatePair(meta,a,b,true,()=>true)
  assert.deepEqual(one.center,[1.5,0,2])
  assert.deepEqual(one.from.axis,[.6,.8])
  assert.equal(gatePair(meta,a,b,true,()=>true).length,1)
  const pair=gatePair(meta,a,b,false,p=>!p.paid)
  assert.equal(pair[0].eligible,true)
  assert.equal(pair[1].eligible,false)
  assert.deepEqual(pair[1].from.axis,[-.6,-.8])
  station('test','test',pair)
  assert.notEqual(pair[0].directionId,pair[1].directionId)
  assert.equal(pair[0].fieldVerified,false)
})
test('Unresolved endpoints remain ineligible; duplicate directional entries are refused',()=>{
  const x=link({id:'s',physicalId:'s',direction:'up',kind:'stairs',provenance:'test',
    from:endpoint([0,0,0],null,null),to:endpoint([0,1,1],null,null)},['unresolved-fare'])
  assert.equal(x.eligible,false)
  station('test','test',[x])
  assert.throws(()=>station('test','test',[x,x]),/duplicate/)
  assert.throws(()=>station('test','test',[{...x,eligible:true,why:'model-observation-only',directionKnown:true}]))
})
test('Source disagreements hold both directions and preserve unrelated lines',()=>{
  function held(id,aliases,lo='1F',hi='B1'){
    return liftHolds('st-'+id).some(h=>h.match(new Set(aliases),{floor:lo},{floor:hi}))
  }
  for(const id of ['0044-516','0168-265'])assert(held('0156',[id]))
  assert(!held('0156',['UI-1','L1-23-0']))
  assert(held('0153',['0164-984']))
  assert(held('0153',[],'B5','B4'))
  assert(!held('0153',['street-E3','L1-2']))
  assert(held('0150',['entry-0104-656']))
  assert(held('0150',['entry-0104-656-out'],'B1','1F'))
  assert(!held('0150',['entry-E1']))
  for(let n=1;n<=4;n++){
    assert(held('0412',['st-0412-E'+n]))
    assert(held('0412',['0125-52'+(n+3)]))
  }
  assert(held('0412',[],'3F','2F'))
  assert(!held('0412',['st-0412-E7'],'1F','2F'))
})
