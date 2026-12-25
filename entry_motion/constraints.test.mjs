import test from 'node:test'
import assert from 'node:assert/strict'
import {TimeModel} from '../temporal_live/live.mjs'
import {cellSurface} from '../station_system/tracking.mjs'
import {EntryWalk, approach} from './entry.mjs'
import {LocalEntry} from './local.mjs'
import {SurfaceHeight, trace as traceHeight} from '../surface_height/live.mjs'
import {OffsetHeight, trace as traceOffset} from '../surface_height/offset.mjs'
import {SafeHeight} from '../surface_height/safe.mjs'

// Deterministic empty radio ensemble. Exercise the actual clock, filter,
// surface and walking code without reading model, device or station files.
const width = [[56,16],[32,16],[32,16],[32,24],[24,3]]
const model = new TimeModel({kind:'time', model:width.map(([n,m])=>[
  Array.from({length:n},()=>Array(m).fill(0)), Array(m).fill(0)
])})
const heights = [SurfaceHeight,OffsetHeight,SafeHeight]
const dirs = [[1,0],[-1,0],[0,1],[0,-1]]
const pitch = .15
const pressureAt = y=>1013*Math.exp(-y/8434.5)
function forbid(obj,keys) {
  for (const key of keys) Object.defineProperty(obj,key,{
    get(){assert.fail('private evaluator field was read: '+key)}
  })
  return obj
}
const deny = ['route','routes','destination','target','goal','navigator','intendedGate','truth','labels']
const app = forbid({stationFloorLabel:(_,label)=>label},deny)

// Each tuple is [column, row, height in mm, floor]. Only consecutive
// cells on the polyline are connected, even when two decks overlap.
function line(n=14) {return Array.from({length:n},(_,i)=>[i,0,0,'B1'])}
function lattice(points=line(),gate=Infinity) {
  const cells = Int32Array.from(points.flatMap(([x,z,h])=>[x,z,h,0]))
  const count = points.length
  const links = new Int32Array(4*count).fill(-1)
  for(let i=1;i<count;i++){
    const lane=dirs.findIndex(([x,z])=>points[i][0]-points[i-1][0]===x&&points[i][1]-points[i-1][1]===z)
    assert(lane>=0,'fixture must use orthogonally adjacent cells')
    links[(i-1)*4+lane]=i
    links[i*4+(lane^1)]=i-1
  }
  const m = {
    data:forbid({station:'fixture',count,gates:[{}],exceptions:[]},deny),
    cells,links,pitch,blockers:new Set(),wrongWay:new Uint8Array(links.length),
    manualRun:new Uint8Array(count),walked:[],
    xyz:i=>[points[i][0]*pitch,points[i][2]/1000,points[i][1]*pitch],
    floor:i=>points[i][3],
    nearest(p){return points.findIndex((_,i)=>this.xyz(i).every((x,k)=>x===p[k]))},
    step(i,x,z){
      if(!x&&!z)return i
      const lane=dirs.findIndex(([a,b])=>x===a&&z===b)
      assert(lane>=0)
      return this.wrongWay[4*i+lane]?-1:links[4*i+lane]
    },
    walk(w,x,z,metres){
      assert(Math.abs(metres-pitch)<1e-6)
      const i=this.step(w.i,Math.round(x/pitch),Math.round(z/pitch))
      assert(i>=0&&!this.blockers.has(i),'collision or forbidden reverse step')
      assert(!this.manualRun[i]||this.manualRun[w.i],'unconfirmed flight entry')
      this.walked.push(i)
      return {...w,i,point:this.xyz(i),paid:i>=gate?0:-1}
    }
  }
  return forbid(m,deny)
}

function init(Type,m=lattice(),start=0){
  const s=cellSurface(app,m,start)
  const t=new Type(model,s,0,app,m)
  const frame=(updates={})=>{
    const ms=t.index*500
    return {station:s.id,ms,sensorMs:ms,xy:[s.point[0],s.point[2]],delta:[0,0],
      pressure:1013,pressureMs:ms,...updates}
  }
  const emit=(updates={})=>{
    const a=frame(updates)
    if(heights.includes(Type))return t.step(a)
    const f=updates.reference??-1
    return t.step({...a,base:[...a.xy,f],reference:f,grid:t.index%2?null:{tick:t.index,candidates:[]}})
  }
  return {m,s,t,frame,emit}
}

test('entry direction applies to all four lanes, never to ordinary corridors or disembarking',()=>{
  for (const [lane,[x,z]] of dirs.entries()){
    const m=lattice([[0,0,0,'B1'],[x,z,100,'B1'],[2*x,2*z,200,'B1']])
    const f=(dx,dz)=>approach(m,dx,dz)
    assert.equal(f(0,0).step(0,x,z),1)
    m.wrongWay[4+(lane^1)]=1
    m.wrongWay[8+(lane^1)]=1
    assert.equal(f(.039*x,.039*z).step(0,x,z),-1)
    assert.equal(f(.04*x,.04*z).step(0,x,z),1)
    assert.equal(f(-x,-z).step(0,x,z),-1)
    assert.equal(f(z,-x).step(0,x,z),-1)
    assert.equal(f(.44*x+.9*z,.44*z-.9*x).step(0,x,z),-1)
    assert.equal(f(.46*x+.88*z,.46*z-.88*x).step(0,x,z),1)
    assert.equal(f(-x,-z).step(1,x,z),2)
    assert.equal(f(-x,-z).step(1,-x,-z),-1)
    assert.equal(f(x,z).step(2,x,z),-1)
    assert.equal(f(x,z).step(1,0,0),1)
  }
})

test('EntryWalk drops a queued irreversible entry after direction changes and restores its map',()=>{
  const {t,m}=init(EntryWalk)
  m.wrongWay[5]=1
  t.previous=-1
  t.trail=[1,2]
  t.integrate([-.15,0],-.15,0)
  assert.deepEqual(t.plan(-1,2),[])
  assert.deepEqual(t.trail,[])
  assert.equal(t.map,m)
})

for (const [name,trace] of [['height',traceHeight],['offset',traceOffset]]){
  test(name+' trace preserves physical constraints during local search and recovery',()=>{
    for(const recover of [false,true]){
      const m=lattice(line(4))
      // Look one cell past the last point. Recovery stops inside 20 cm.
      const search=()=>trace(m,0,[.60,0],null,recover)
      assert.deepEqual(search(),[1,2,3])
      m.wrongWay[5]=1
      assert.deepEqual(trace(m,3,[0,0],null,recover),[2,1])
      m.blockers.add(1)
      assert.deepEqual(search(),[])
      m.blockers.clear()
      m.manualRun[1]=1
      assert.deepEqual(search(),[])
      assert.deepEqual(trace(m,1,[.60,0],null,recover),[2,3])
      m.manualRun[1]=0
      m.cells[6]=286
      assert.deepEqual(search(),[])
      // The registered pair cache belongs to an immutable map instance.
      for(const mm of [286,340,341]){
        const high=lattice([[0,0,0,'B1'],[1,0,mm,'B1'],[2,0,0,'B1']])
        high.data.exceptions=[[0,1]]
        assert.deepEqual(trace(high,0,[.45,0],null,recover),mm<=340?[1]:[],
          'only the exact pair within the height bound is permitted')
      }
      assert.deepEqual(trace(m,0,[25,0],null,recover),[])
    }
  })

  test(name+' higher deck proposals must use the U stair instead of hopping to the adjacent landing',()=>{
    const path=Array.from({length:10},(_,i)=>[i<5?i:9-i,+(i>4),i*200,i<5?'B1':'G'])
    const m=lattice(path)
    for(const recover of [false,true]){
      const selected=trace(m,0,[0,.15],1.8,recover)
      assert(selected.length>=7 && selected.length<=9,'must reach the upper leg within two cells')
      assert.deepEqual(selected,Array.from({length:selected.length},(_,i)=>i+1))
      assert.deepEqual(trace(m,0,[0,.15],null,recover),[])
      m.blockers.add(4)
      assert(trace(m,0,[0,.15],1.8,recover).every(i=>i<4))
      m.blockers.clear()
    }
  })
}

for(const Type of [EntryWalk,LocalEntry,...heights]){
  test(Type.name+' pays only by crossing, cannot reverse through a forbidden edge, and resets plans on a gap',()=>{
    const {t,m,s,emit}=init(Type,lattice(line(),2))
    assert.equal(emit().status,'mapped')
    m.wrongWay[4*2+1]=1
    const r=emit({xy:[.45,0],delta:[.45,0]})
    assert.equal(r.status,'mapped')
    assert.equal(s.bank,0)
    assert.deepEqual(m.walked,[1,2,3])
    emit({xy:[0,0],delta:[-.45,0]})
    assert.equal(t.cell,2)
    assert.equal(s.bank,0)
    t.trail=[1,0]
    const missing=emit({sensorMs:null,xy:[0,0],delta:[-.45,0]})
    assert.equal(missing.status,'missing')
    assert.equal(missing.point,undefined)
    assert.equal(t.cell,2)
    assert.deepEqual(t.trail,[])
    assert.equal(t.conflict,0)
    assert.equal(t.angles.length,0)
    assert.equal(t.map,m)
  })

  test(Type.name+' does not treat stale, repeated, invalid or missing updates as hits',()=>{
    const {t,m,emit}=init(Type)
    emit()
    const invalid=[{sensorMs:0},{sensorMs:499},{sensorMs:null},{xy:[NaN,0]},
      {delta:[0,Infinity]},{delta:[1.51,0]}]
    for(const a of invalid){
      const before=t.index
      const r=emit({xy:[.3,0],delta:[.3,0],...a})
      assert.equal(r.status,'missing')
      assert.equal(r.point,undefined)
      assert.equal(t.index,before+1,'invalid data must account for its half-second tick')
      assert.equal(t.cell,0)
    }
    assert.deepEqual(m.walked,[])
    const r=emit({xy:[10,0],delta:[1.5,0]})
    assert.equal(r.status,'unresolved')
    assert(r.residual>5)
    assert(t.cell<=10)
  })

  test(Type.name+' cannot walk through a blocker even with high pressure change or a distant estimate',()=>{
    const {m,t,emit}=init(Type)
    m.blockers.add(1)
    emit()
    let blocked=0
    for(let k=1;k<=7;k++){
      const r=emit({xy:[k*.75,0],delta:[.75,0],pressure:pressureAt(k)})
      if(r.status==='blocked')blocked++
      else assert.equal(r.status,'unresolved')
      assert.equal(t.cell,0)
    }
    assert(blocked>0)
    assert.deepEqual(m.walked,[])
  })
}

for(const Type of [EntryWalk,LocalEntry]){
  test(Type.name+' external floor mode reports a conflict instead of switching while stopped',()=>{
    const {emit,t}=init(Type)
    emit()
    assert.equal(emit({reference:3}).status,'level_pending')
    assert.equal(t.cell,0)
  })
}

for(const Type of heights){
  test(Type.name+' accepts horizontal data only and does not consult route, destination, paid-zone or floor labels',()=>{
    const {frame,t,s}=init(Type,lattice([[0,0,0,'B1'],[1,0,140,'G']]))
    assert.throws(()=>t.step(frame({xy:[0,0,-1]})))
    assert.equal(t.index,0)
    const guard=a=>forbid(a,[...deny,'floor','height','reference','grid','base','paid','bank'])
    t.step(guard(frame()))
    const r=t.step(guard(frame({xy:[.15,0],delta:[.15,0]})))
    assert.equal(r.status,'mapped')
    assert.equal(r.floor,'G')
    assert.equal(s.floor,'G')
    assert.equal(r.fieldVerified,false)
  })

  test(Type.name+' pressure cannot move a stopped user, even beside a one-way staircase',()=>{
    const {m,t,emit}=init(Type,lattice([[0,0,0,'B1'],[1,0,200,'G']]))
    m.wrongWay[5]=1
    for(let j=0;j<12;j++){
      const r=emit({xy:[.15,0],pressure:pressureAt(j*.3)})
      assert.equal(r.floor,'B1')
      assert.equal(t.cell,0)
    }
    assert.deepEqual(m.walked,[])
  })
}

// SafeHeight is the corrected adapter. The earlier two versions stay frozen
// for reproducing the original experiments, not for asserting these fixes.
test('SafeHeight rejects bad clocks and wrong stations before consuming pressure or a horizontal tick',()=>{
  for(const bad of [{station:'elsewhere'},{ms:501},{ms:1000},{sensorMs:501},{sensorMs:-1},
      {pressureMs:501},{pressureMs:-1},{pressureMs:499.9}]){
    const {t,emit}=init(SafeHeight)
    emit()
    assert.throws(()=>emit({...bad,pressure:pressureAt(4)}))
    assert.equal(t.index,1)
    const retry=emit({xy:[.15,0],delta:[.15,0]})
    assert.equal(retry.status,'mapped')
    assert.equal(t.index,2)
    assert.equal(t.cell,1)
  }
})

test('SafeHeight never commits through an unregistered floor, even between two known cells',()=>{
  for(const x of [.15,.30]){
    const m=lattice([[0,0,0,'B1'],[1,0,180,'unknown'],[2,0,300,'G']])
    const {emit,t,s}=init(SafeHeight,m)
    emit()
    const r=emit({xy:[x,0],delta:[x,0]})
    assert.equal(r.status,'level_pending')
    assert.equal(r.point,undefined)
    assert.equal(t.cell,0)
    assert.deepEqual(m.walked,[])
    assert.equal(s.floor,'B1')
    assert.equal(emit().status,'mapped','a later valid fix must still work')
  }
})

test('SafeHeight keeps the last sensor time after dropping a malformed reading',()=>{
  const {emit,t}=init(SafeHeight)
  emit()
  assert.equal(emit({sensorMs:300,xy:[NaN,0]}).status,'missing')
  assert.throws(()=>emit({sensorMs:299}))
  assert.equal(t.index,2)
  assert.equal(emit().status,'mapped')
})

test('SafeHeight long-range recovery obeys directed edges and height, collision and blind-flight limits',()=>{
  for(const condition of ['open','wrongWay','blocked','manual','height','outOfRange']){
    const m=lattice(line(180))
    if(condition==='wrongWay')m.wrongWay[4*40]=1
    if(condition==='blocked')m.blockers.add(40)
    if(condition==='manual')m.manualRun[40]=1
    if(condition==='height')m.cells[4*40+2]=341
    const {t,emit}=init(SafeHeight,m)
    emit()
    // Inject the accumulated projection drift, not a long physical movement.
    t.xy=[condition==='outOfRange'?49:25.5,0]
    t.conflict=1
    emit({xy:[.15,0],delta:[.15,0]})
    if(condition==='open'){
      assert.equal(t.longRepairs,1)
      assert.deepEqual(m.walked,[1,2],'only one observation budget may be spent')
      assert(t.rescue.length>100)
      assert.equal(emit({sensorMs:null}).status,'missing')
      assert.deepEqual(t.rescue,[])
      assert.equal(t.cell,2)
    }else{
      assert.equal(t.longRepairs,0)
      assert.deepEqual(t.rescue,[])
      assert.deepEqual(m.walked,[])
    }
  }
})

test('SafeHeight does not learn a pressure offset from missing horizontal observations',()=>{
  for(const invalid of [{sensorMs:0},{sensorMs:499},{sensorMs:null},{xy:[NaN,0]},{delta:[1.51,0]}]){
    const {t,emit}=init(SafeHeight)
    emit()
    let repeated=0
    for(let j=1;j<14;j++){
      const bad=Object.hasOwn(invalid,'sensorMs')&&invalid.sensorMs===499?{sensorMs:500*j-501}:invalid
      if(bad.sensorMs<0){emit({sensorMs:null});continue}
      const before=t.flat.length,zero=t.zero
      const r=emit({...bad,pressure:pressureAt(.4)})
      assert.equal(r.status,'missing')
      assert(t.flat.length<=before,'invalid horizontal data grew the flat window')
      assert.equal(t.zero,zero)
      repeated++
    }
    assert(repeated>=10)
  }
})
