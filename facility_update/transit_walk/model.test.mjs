import test from 'node:test'
import assert from 'node:assert/strict'
import {cached} from './cache.mjs'
import {flatEdge,rawFlight,explore,assemble,lane} from './model.mjs'
import {modeAllowed,rides,play} from './physical.mjs'
import {candidate,extend} from './extension.mjs'

function scene(){
  const n=27,pitch=.15,cells=new Int16Array(4*n),links=new Int32Array(4*n).fill(-1)
  for(let i=0;i<n;i++){
    cells[4*i]=i
    cells[4*i+2]=150*Math.min(13,Math.max(i-7,0))
    if(i+1<n){links[4*i]=i+1;links[4*(i+1)+1]=i}
  }
  const g={pitch,cells,links,manualRun:new Uint8Array(n),wrongWay:new Uint8Array(4*n),
    blockers:new Set(),fare:new Uint8Array(4*n),data:{count:n,gates:[]},
    floor:i=>i<8?'B2':'B1',xyz:i=>[i*pitch,cells[4*i+2]/1000,0],
    nearest:p=>Math.round(p[0]/pitch),
    walk(w,x,z,d){
      const k=4*w.i+(x>0?0:1),i=links[k]
      if(i<0||z||Math.abs(d-pitch)>.0001||this.wrongWay[k])return w
      return {...w,i,point:this.xyz(i)}
    }}
  const ctx={g,label:g.floor,layer:g.floor,zone:()=>true,extra:new Set()}
  const pos=(x,d)=>({floor:g.floor(x),paid:true,point:g.xyz(x),axis:[d,0]})
  const l={kind:'stairs',provenance:'app-flight',straightProbe:true,eligible:false,
    directionKnown:true,fieldVerified:false,operationVerified:false,routeEligible:false,
    declaredFloors:['B2','B1'],physicalId:'flight',
    why:'model-floor-conflict|same-floor|height-or-floor-unresolved'}
  const up={...l,directionId:'up',direction:'up',from:pos(8,1),to:pos(20,1)}
  const down={...l,directionId:'down',direction:'down',from:pos(20,-1),to:pos(8,-1)}
  return {g,ctx,up,down,pos}
}
test('cache isolates each navigator and does not merge infinite limits',()=>{
  let n=0
  const g={field(){return new Int32Array([++n,0,7])}}
  const x=cached(g,24)
  x.field(1,false,Infinity)[2]=3
  assert.deepEqual([...x.field(1,false,Infinity)],[1,0,7])
  assert.equal(x.field(1,false,-Infinity)[0],2)
  x.field(2)
  assert.equal(x.field(1,false,Infinity)[0],4)
})
test('normal mode excludes every lift position before replay',()=>{
  for(const name of ['entryLift','lift','bridgeLift','publicLifts','paidLifts']){
    const r={[name]:name.endsWith('s')?[{}]:{}}
    assert.equal(modeAllowed(r,'normal'),false)
    assert.equal(modeAllowed(r,'elevator'),true)
    assert.equal(rides(r),1)
    assert.equal(play({}, {route:r},'normal',[],{}).reason,'normalLift')
  }
  assert.equal(modeAllowed({stepFree:true},'normal'),true)
  assert.equal(modeAllowed({},'invalid'),false)
})
test('an explicitly directed escalator never supplies the opposite arc',()=>{
  const {up,down,ctx,pos,g}=scene()
  g.wrongWay[4*8+1]=1
  const a={...up,kind:'escalator',eligible:true,modelOperation:'up',from:pos(7,1)}
  const b={...down,kind:'escalator',eligible:true,modelOperation:'up',to:pos(7,-1)}
  assert.ok(rawFlight(ctx,a))
  assert.equal(rawFlight(ctx,b),null)
  assert.equal(rawFlight(ctx,{...b,modelOperation:'down'}),null)
  assert.equal(rawFlight(ctx,{...a,modelOperation:'manual'}),null)
  g.manualRun[11]=1
  assert.equal(rawFlight(ctx,a),null)
})
test('last upper-group tread continues to a real lower landing and back',()=>{
  const {ctx,up,down}=scene()
  const before=JSON.stringify([up,down])
  assert.equal(candidate(up),true)
  const e=extend(ctx,up,down)
  assert.ok(e)
  assert.equal(e.path[0],7)
  assert.equal(e.path.at(-1),20)
  assert.equal(ctx.label(e.path[0]),'B2')
  assert.equal(ctx.label(e.path[1]),'B1')
  assert.equal(before,JSON.stringify([up,down]))
})
test('floor aliases and unrelated failures may not be promoted',()=>{
  for(const edit of [
    t=>t.up.why+='|fare-conflict',t=>t.down.declaredFloors=['B1','B1'],
    t=>t.up.kind='elevator',t=>t.down.eligible=true,
    t=>t.g.blockers.add(7),t=>t.g.fare[4*7]=1,t=>t.g.wrongWay[4*9]=1,
    t=>t.g.manualRun[8]=1,t=>t.g.cells[4*8+2]=500,
    t=>t.ctx.label=i=>'B1',t=>t.ctx.zone=i=>i===7?null:true,
    t=>t.g.floor=i=>i<7?'B3':'B1',t=>t.g.links[4*7]=-1,t=>t.g.blockers.add(24)
  ]){
    const t=scene()
    edit(t)
    assert.equal(extend(t.ctx,t.up,t.down),null)
  }
})
test('a candidate graph has no shortcut through a step or an elevator',()=>{
  const {ctx,g,up,down}=scene(),path=extend(ctx,up,down).path
  assert.equal(flatEdge(ctx,7,8),false)
  const a={path,l:{...up,kind:'elevator'}}
  const chart={from:new Map([[7,[a]]]),to:new Map([[20,[a]]])}
  assert.equal(explore(ctx,2,true,chart)(25),null)
  a.l=up
  assert.deepEqual(explore(ctx,2,true,chart)(25).steps,Array.from({length:24},(_,k)=>k+2))
  assert.equal(explore(ctx,25,true,chart)(2),null)
  ctx.zone=()=>false
  a.l={kind:'stairs',from:{paid:false}}
  assert.equal(explore(ctx,25,false,chart)(2).steps[0],2)
  g.fare[4*4]=1
  assert.equal(explore(ctx,25,false,chart)(2),null)
})
test('full join rejects missing lanes and loops',()=>{
  assert.equal(lane({before:0,after:2,across:[1,0]}),null)
  assert.deepEqual(lane({before:0,after:2,across:[1,2]}),[0,1,2])
  const pre={steps:[0,1],arcs:[]},post={steps:[2,3],arcs:[]}
  assert.deepEqual(assemble(pre,[1,2],post).path,[0,1,2,3])
  assert.equal(assemble(pre,[0,2],post),null)
  assert.equal(assemble(pre,[1,2],{steps:[2,0],arcs:[]}),null)
})
