import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {supported,admissible,splitTransfer,search,walk,eligible,compile} from './grid.mjs'
import {liftGraph,testGraph,check} from './approach.mjs'
import {validate} from './audit.mjs'
const load=name=>JSON.parse(readFileSync(new URL(name,import.meta.url)))

function scene(){
  const data={station:'fixture',count:6,gates:[{}]}
  const links=new Int32Array(24).fill(-1),cells=new Int16Array(24)
  for(let i=0;i<6;i++){
    cells[4*i]=i%3
    cells[4*i+2]=i<3?0:4000
    if(i%3<2){links[4*i]=i+1;links[4*(i+1)+1]=i}
  }
  const g={cells,links,data,fare:new Uint8Array(24),wrongWay:new Uint8Array(24),
    manualRun:new Uint8Array(6),pitch:1,blockers:new Set(),
    floor:i=>i<3?'A':'B',xyz:i=>[i%3,cells[4*i+2]/1000,0],
    nearest:q=>Math.round(q[0])+(q[1]>2?3:0),
    walk(w,x,z,d){
      const j=links[4*w.i+(x>0?0:1)]
      if(j<0||z||d!==1)return w
      return {...w,i:j,point:g.xyz(j)}
    }}
  const app={stationFloorLabel:(k,v)=>v}
  const l={kind:'elevator',eligible:true,directionKnown:true,routeEligible:false,
    operationVerified:false,fieldVerified:false,directionId:'up',
    from:{point:g.xyz(2),floor:'A',paid:false},to:{point:g.xyz(5),floor:'B',paid:false}}
  const row={links:[l],station:'fixture',scene:true,pinned:true}
  return {app,g,row,l}
}
const trace=g=>search(g,g.floor,0,[2],new Int32Array(6),new Int32Array(6))[2]
test('reject unpinned, inferred, simulation-only and unknown-direction links',()=>{
  const {app,g,row,l}=scene()
  assert.equal(eligible(l),true)
  for(const mod of [{directionKnown:false},{observationOnly:true},{simulationOnly:true},
    {routeEligible:true},{provenance:'inferred'},{kind:'gate'},{kind:'stairs'}]){
    assert.equal(eligible({...l,...mod}),false)
  }
  row.pinned=false
  assert.throws(()=>compile(app,g,row))
  assert.throws(()=>liftGraph(app,g,row))
})
test('door requires supported paid state, level, height and cell',()=>{
  const {g,l}=scene()
  assert.equal(supported(g,g.floor,l.from),2)
  for(const mod of [{floor:'B'},{paid:null},{point:[2,.22,0]},{point:[2,0,1]}]){
    assert.equal(supported(g,g.floor,{...l.from,...mod}),-1)
  }
  g.blockers.add(2)
  assert.equal(supported(g,g.floor,l.from),-1)
})
test('a one-sided fare flag or missing reverse link prevents both directions',()=>{
  assert.equal(trace(scene().g),1)
  for(const change of [g=>g.fare[0]=1,g=>g.fare[5]=1,g=>g.wrongWay[5]=1,
    g=>g.links[5]=-1,g=>g.manualRun[1]=1,g=>g.cells[6]=66]){
    const {g}=scene()
    change(g)
    assert.equal(admissible(g,0,0),-1)
    assert.equal(admissible(g,1,1),-1)
    assert.equal(trace(g),-1)
  }
  const {g}=scene()
  g.floor=i=>i?'B':'A'
  assert.equal(trace(g),-1)
})
test('conditional transfer and unexpected payment changes cannot become flat walk',()=>{
  const {g}=scene()
  const t={lane:[.5,0,0],normal:[1,0],a:[.5,0,-1],b:[.5,0,1]}
  assert.equal(splitTransfer(t,g.xyz(0),g.xyz(1)),true)
  assert.equal(splitTransfer(t,g.xyz(3),g.xyz(4)),false)
  assert.equal(splitTransfer(t,[0,0,3],[1,0,3]),false)
  g.data.transfer=t
  assert.equal(trace(g),-1)
  assert.equal(walk(g,g.floor,[0,1,2],0,true),false)
  delete g.data.transfer
  assert.equal(walk(g,g.floor,[0,1,2],0,true),true)
  const move=g.walk
  for(const mod of [{transferred:true},{paid:-1},{i:0}]){
    g.walk=(...a)=>({...move(...a),...mod})
    assert.equal(walk(g,g.floor,[0,1,2],0,true),false)
  }
})
test('only registered lift direction is exposed, flat and return controls stay unconfirmed',()=>{
  const {app,g,row}=scene()
  const graph=liftGraph(app,g,row)
  const l=graph.services[0]
  assert.equal(graph.next(l.b).some(e=>e.kind==='elevator'),false)
  assert.deepEqual(graph.next({...l.a}),[])
  const score=testGraph(graph,1)
  check(score)
  assert.equal(score.correct,1)
  assert.equal(score.trials,1)
})
test('identical destination heights with competing services remain unresolved',()=>{
  const {app,g,row,l}=scene()
  row.links.push({...l,directionId:'other-up'})
  const score=testGraph(liftGraph(app,g,row),1)
  check(score)
  assert.equal(score.ambiguous,2)
  assert.equal(score.pending,2)
})
test('missing exit aisle is counted and no alternative doorway invented',()=>{
  const {app,g,row}=scene()
  g.fare[4*4]=1
  const score=testGraph(liftGraph(app,g,row),1)
  check(score)
  assert.equal(score.entryOnly,1)
  assert.equal(score.trials,0)
})
test('all 102 station IDs and totals, exclusive reasons and synthetic controls',()=>{
  const report=load('summary.json'),probe=load('approach.json')
  validate(report)
  assert.equal(probe.synthetic,true)
  assert.equal(probe.fieldVerified,false)
  assert.equal(probe.routeAuthorization,false)
  assert.deepEqual(Object.keys(report.stations).sort(),Object.keys(probe.stations).sort())
  const all={},count={}
  for(const [id,{z}] of Object.entries(report.stations)){
    assert.equal(z.trials,z.gates*z.vertical*2,id)
    assert.equal(z.accepted,(z.straight??0)+(z.around??0),id)
    const reasons=['fare','level','gate','landing','coincident','height','disconnected','replay']
    assert.equal(z.trials,reasons.reduce((n,k)=>n+(z[k]??0),z.accepted),id)
    const r=probe.stations[id]
    assert.equal(r.loaded+r.held,z.elevator,id)
    check(r)
    for(const [k,n] of Object.entries(r)){
      all[k]=(all[k]??0)+n
      count[k]=(count[k]??0)+ +(n>0)
    }
  }
  assert.deepEqual(all,probe.total)
  assert.deepEqual(count,probe.withMetric)
})
