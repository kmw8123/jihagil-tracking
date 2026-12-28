import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {conditions,replay,restore,next,cause,certify,complete} from './contact.mjs'
import {verify} from './audit.mjs'
import {reachable} from './details.mjs'
function fixture(){
  const n=25,pitch=.15
  const cells=new Int16Array(4*n),links=new Int32Array(4*n).fill(-1)
  for(let i=0;i<n;i++){
    cells[4*i]=i
    cells[4*i+2]=150*Math.min(11,Math.max(i-7,0))
    if(i+1<n){links[4*i]=i+1;links[4*(i+1)+1]=i}
  }
  const g={data:{count:n,exceptions:[],gates:[{}]},cells,links,pitch,
    floor:i=>i<15?'A':'B',xyz:i=>[i*pitch,cells[4*i+2]/1000,0],
    nearest:p=>Math.round(p[0]/pitch),blockers:new Set(),
    manualRun:new Uint8Array(n),wrongWay:new Uint8Array(4*n),fare:new Uint8Array(4*n),
    walk(w,x,z,d){
      const k=4*w.i+(x>0?0:1),i=links[k]
      if(i<0||z||Math.abs(d-pitch)>.0001||this.wrongWay[k])return w
      const paid=this.fare[k]?(i===2?0:-1):w.paid
      return {...w,paid,i,point:this.xyz(i)}
    }}
  g.fare[4]=1;g.fare[9]=1
  const step=(i,d)=>({point:[i*pitch,cells[4*i+2]/1000,i===8?.12:0],
    floor:g.floor(i),axis:[d,0],paid:true})
  const link={kind:'stairs',eligible:true,directionKnown:true,routeEligible:false,
    operationVerified:false,fieldVerified:false,straightProbe:true,
    provenance:'app-flight',physicalId:'a',declaredFloors:['A','B']}
  const up={...link,directionId:'rise',direction:'up',from:step(8,1),to:step(18,1)}
  const down={...link,directionId:'fall',direction:'down',from:step(18,-1),to:step(8,-1)}
  const gates=[false,true].map(p=>({i:p?2:1,j:p?1:2,valid:true,
    l:{bankId:'g',bankIndex:0,from:{paid:p},to:{paid:!p}}}))
  const vertical=[{l:up,i:-1,j:18},{l:down,i:18,j:-1}]
  const outcomes=gates.map((gate,i)=>({gate,item:vertical[i],before:!!i,
    reason:'landing',k:2,h:-1}))
  const c={label:g.floor,gates,vertical,bridges:[],outcomes}
  const cert=()=>certify(conditions(g,c),up,down)
  return {g,c,up,down,cert}
}
test('two opposed stair directions keep their own gate sides and both aprons',()=>{
  const {g,c,up,cert}=fixture()
  assert.equal(cause(g,c.label,up.from),'offset')
  const r=cert()
  assert.equal(r.reason,'certified')
  assert.equal(r.ascent.stairs[0],7)
  assert.equal(r.ascent.stairs.at(-1),18)
  assert.deepEqual(r.ascent.stairs.slice().reverse(),r.descent.stairs)
  assert.equal(r.descent.exit.at(-1),3)
  const x=restore(g,c)
  assert.equal(x.added.length,2)
  assert.equal(c.bridges.length,0)
  assert.equal(c.outcomes[0].item.i,-1)
  assert.equal(c.outcomes[0].item.l.from.point[2],.12)
  assert.deepEqual(x.added[0].path,[2,3,4,5,6,7])
  assert.deepEqual(x.added[1].path,[7,6,5,4,3,2])
  c.bridges.push(c.outcomes[1])
  assert.equal(restore(g,c).added.length,0)
})
test('no implicit return, invented axis, unresolved fare zone or unverified arm',()=>{
  for(const edit of [
    f=>f.down.directionKnown=false,f=>f.down.provenance='inferred',
    f=>f.down.physicalId='b',f=>f.down.from.axis=[0,1],
    f=>f.c.gates[1].valid=false,f=>f.up.from.paid=false,
    f=>f.up.declaredFloors=['A','C'],f=>f.up.to.floor='C',
    f=>f.up.from.point[2]=.36,f=>f.g.nearest=(p,r)=>r===.34?8:18]){
    const s=fixture()
    edit(s)
    assert.notEqual(s.cert().reason,'certified')
  }
})
test('barriers, wrong-way steps, missing reverse edges and hidden transfer all block',()=>{
  for(const change of [g=>g.blockers.add(10),g=>g.fare[4*11+1]=1,
    g=>g.links[4*11+1]=-1,g=>g.wrongWay[4*10]=1,
    g=>g.manualRun[10]=1,g=>g.cells[4*10]=50,
    g=>g.data.transfer={lane:[1.55,.45,0],normal:[1,0],a:[1.55,.45,-1],b:[1.55,.45,1]}]){
    const {g,c}=fixture()
    change(g)
    assert.equal(restore(g,c).added.length,0)
  }
})
test('raw and displayed floors cannot diverge, recur or skip a level silently',()=>{
  const s=fixture(),label=s.c.label
  s.c.label=i=>i===13?'C':label(i)
  assert.equal(s.cert().reason,'spine')
  s.c.label=label
  s.g.floor=i=>i===16?'A':label(i)
  assert.equal(s.cert().reason,'spine')
  s.g.floor=i=>i===14?'C':label(i)
  assert.equal(s.cert().reason,'spine')
})
test('a large stair riser requires an explicit app exception, hard ceiling remains',()=>{
  const {g,c}=fixture()
  const edge=()=>next({...conditions(g,c),paid:true},8,0)
  g.cells[4*9+2]=456
  assert.equal(edge(),-1)
  g.data.exceptions=[[9,8]]
  assert.equal(edge(),9)
  g.cells[4*9+2]=491
  assert.equal(edge(),-1)
})
test('no exit or interrupted stair movement does not count as arrival',()=>{
  const {g,c,cert}=fixture()
  g.blockers.add(21)
  assert.equal(cert().reason,'top')
  g.blockers.clear()
  const step=g.walk
  g.walk=function(w,...args){
    const p=step.call(this,w,...args)
    return w.i===11?{...p,transferred:true}:p
  }
  assert.equal(restore(g,c).added.length,0)
  const w={i:7,point:g.xyz(7),paid:0}
  assert.equal(replay(g,w,[7,9]),null)
})
test('a blocked gate or failed fare switch prevents a complete traversal',()=>{
  const {g,c}=fixture(),{r,w,path}=restore(g,c).added[0]
  assert.equal(complete(g,r,w,path),true)
  assert.equal(complete(g,r,w,path.slice(1)),false)
  g.fare[4]=0
  assert.equal(complete(g,r,w,path),false)
})
test('diagnostic height changes never override protected boundaries',()=>{
  const {g,c}=fixture()
  const seen=d=>reachable(conditions(g,c),2,d,Infinity)
  assert.equal(seen(65)[14],0)
  assert.equal(seen(285)[14],1)
  assert.equal(seen(285)[15],0)
  assert.equal(seen(285)[1],0)
  g.manualRun[10]=1
  assert.equal(seen(285)[14],0)
})
const load=name=>{
  const bytes=readFileSync(new URL(name,import.meta.url))
  assert.ok(bytes.length<500000)
  return JSON.parse(bytes,(_,v)=>{
    if(Array.isArray(v))assert.ok(v.length<=100)
    return v
  })
}
test('102-station baseline, all retained pairs, held pairs and aggregate limits',()=>{
  const report=load('summary.json'),details=load('details.json')
  verify(report)
  assert.equal(report.totals.stations,102)
  assert.equal(report.totals.before.accepted,1789)
  assert.equal(report.totals.after.accepted,1969)
  assert.equal(report.totals.m.landing,140)
  assert.equal(report.totals.m.landingSupported,140)
  assert.equal(report.totals.m.landingConnected,30)
  assert.equal(details.accepted,0)
  assert.equal(report.stations['st-0156'].m.landingConnected,14)
  for(const [id,z] of Object.entries(report.stations)){
    const {m}=z
    assert.equal(m.landingSupported,m.landingConnected+m.pairHeldHeight+m.pairHeldLevel+m.pairHeldCorridor)
    if(m.pairHeldCorridor){
      const d=details.stations[id]
      assert.equal(d.singleRiser+d.uneven+d.otherHeight+d.separate,m.pairHeldCorridor)
    }
  }
})
