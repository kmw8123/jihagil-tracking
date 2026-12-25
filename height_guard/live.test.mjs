import {Forecast,slope} from './forecast.mjs'
import assert from 'node:assert/strict'
import test from 'node:test'
import {readFileSync} from 'node:fs'
import {TimeModel} from '../temporal_live/live.mjs'
import {cellSurface} from '../station_system/tracking.mjs'
import {Bearing,Guarded,turning} from './live.mjs'

const weights=new TimeModel(JSON.parse(readFileSync(new URL('../temporal_vote/time.json',import.meta.url),'utf8')))
function protect(x,keys){
 for(const key of keys)Object.defineProperty(x,key,{get(){assert.fail('forbidden: '+key)}})
 return x
}
const forbidden=['route','routes','goal','destination','truth','intendedGate','target','navigator','labels']
const app=protect({stationFloorLabel:(_,f)=>f},forbidden)
function hall(Type=Guarded){
 const count=220,pitch=.15
 const m=protect({
  pitch,data:protect({station:'room',count,gates:[{}],exceptions:[]},forbidden),
  cells:new Int32Array(4*count),blockers:new Set(),manualRun:new Uint8Array(count),
  wrongWay:new Uint8Array(4*count),walked:[],
  nearest:p=>Math.round(p[0]/pitch),xyz:i=>[i*pitch,m.cells[4*i+2]/1000,0],
  floor:i=>i<40?'B1':'1F',
  step(i,x,z){return z||!x||i+x>=count||i+x<0||m.wrongWay[4*i+(x<0?1:0)]?-1:i+x},
  walk(w,x,z,d){
    assert(Math.abs(d-pitch)<1e-6&&Math.abs(z)<1e-6)
    const j=m.step(w.i,Math.sign(x),0)
    assert(j>=0&&!m.blockers.has(j)&&!m.manualRun[j])
    m.walked.push(j)
    return {...w,point:m.xyz(j),i:j,paid:j>=10?0:-1}
  }
 },forbidden)
 for(let i=0;i<count;i++)m.cells[4*i]=i
 const s=cellSurface(app,m,0)
 const t=new Type(weights,s,0,app,m)
 function emit(x,d,ok=true){
  const ms=t.index*500
  return t.step(protect({ms,station:'room',sensorMs:ok?ms:null,xy:[x,0],delta:[d,0],pressureMs:ok?ms:null,pressure:1013},
    [...forbidden,'f','reference','floor','base','grid','bank','paid','i','height']))
 }
 emit(0,0)
 return {t,s,m,emit}
}
test('signed bearing is estimated from past movement rather than the replay angle',()=>{
 for(const angle of [-.24,.21,0]){
   const q=new Bearing(),a=.61*Math.cos(angle),b=.61*Math.sin(angle)
   for(let i=1;i<=95;i++)q.observe([a,b],.61*i,0)
   assert(Math.abs(q.bias+angle)<.002)
   assert(Math.abs(q.correct([a,b])[1])<.002)
   q.reset()
   const bias=q.bias
   for(let i=0;i<95;i++)q.observe([i%2?.61:-.61,0],i%2?.61:0,0)
   assert.equal(q.bias,bias)
 }
})
test('turn detector separates noisy straight-line steps from turns and reversals',()=>{
 assert(!turning(null,[1,0]))
 assert(!turning([1,0],[.6,.32]))
 assert(!turning([1,0],[-.01,0]))
 assert(turning([1,0],[0,.5]))
 assert(turning([1,0],[-.6,0]))
})
test('stale repair paths are discarded before a U-turn, and gates must be recrossed on foot',()=>{
 const {t,m,s,emit}=hall()
 for(let i=1;i<=4;i++)emit(.6*i,.6)
 assert.equal(t.cell,16)
 assert.equal(s.bank,0)
 t.trail=[17,18,19,20,21,22]
 t.rescue=[17,18,19,20,21,22]
 const before=m.walked.length
 emit(1.8,-.6)
 assert.equal(t.cancels,1)
 assert.equal(t.cell,12)
 assert.deepEqual(m.walked.slice(before),[15,14,13,12])
 assert.equal(s.bank,0)
 emit(1.2,-.6)
 assert.equal(s.bank,-1)
 assert.deepEqual(t.trail,[])
 assert.deepEqual(t.rescue,[])
})
test('gaps and stops do not move the display or spend expired budgets',()=>{
 const {t,m,s,emit}=hall()
 emit(.6,.6)
 t.rescue=[5,6,7]
 for(let j=0;j<3;j++)assert.equal(emit(20,.6,false).status,'missing')
 const p=s.point
 assert.equal(t.cell,4)
 assert.equal(t.bearing.samples.length,0)
 assert.deepEqual(t.rescue,[])
 emit(20,0)
 assert.deepEqual(s.point,p)
 const r=emit(20,.6)
 assert.equal(t.corrections,1)
 assert.equal(r.status,'unresolved')
 assert(t.cell>4&&t.cell<=11)
 assert(m.walked.every((n,j)=>n===j+1))
})
test('reacquisition respects closed edges, direction, excessive rises and manual connectors',()=>{
 for(const mode of ['wall','direction','rise','manual']){
   const {t,m,s,emit}=hall()
   emit(.6,.6)
   for(let j=0;j<4;j++)emit(4,.6,false)
   if(mode==='wall')m.blockers.add(7)
   if(mode==='direction')m.wrongWay[4*6]=1
   if(mode==='rise')m.cells[4*7+2]=360
   if(mode==='manual')m.manualRun[7]=1
   for(let j=0;j<16;j++)emit(4+j*.6,.6)
   assert.equal(t.cell,6)
   assert.equal(s.bank,-1)
 }
})
test('a rejected tick never changes state and may be retried',()=>{
 const {t,emit}=hall()
 assert.throws(()=>t.step({station:'room',ms:502,sensorMs:500,xy:[0,0],delta:[.6,0]}))
 assert.equal(t.index,1)
 assert.equal(t.bearing.samples.length,0)
 assert.equal(emit(.6,.6).status,'mapped')
 assert.equal(t.cell,4)
})

test('forecast rejects isolated pressure spikes, gaps and a reversed trend',()=>{
 const pressure=metres=>1013*Math.exp(-metres/8434.5)
 assert.equal(slope([1013,1013,1013,1013,1013]),0)
 assert.equal(slope([1013,1013,pressure(4),1013,1013]),0)
 assert.equal(slope([1013,1013,pressure(1)]),0)
 assert.equal(slope([1013,NaN,pressure(1),pressure(2),pressure(3)]),0)
 assert.equal(slope([0,1,2,1,0].map(pressure)),0)
 assert(Math.abs(slope([0,.2,.4,.6,.8].map(pressure))-.3)<1e-8)
 assert.equal(slope([0,-.5,-1,-1.5,-2].map(pressure)),-.5)
})
test('extended offset correction requires a stable, tracked, far-away landing',()=>{
 for(const kind of ['ok','small','excess','rough','drift','near','short','gap']){
   const {t}=hall(Forecast)
   const h=kind==='small'?1:kind==='excess'?3:2
   t.altitude=kind==='gap'?null:h
   t.pressure.origin=kind==='near'?1:-10
   t.flat=Array.from({length:kind==='short'?8:9},()=>({y:h,e:.2,p:0}))
   if(kind==='rough')t.flat[3].p=.15
   if(kind==='drift')t.flat[4].e=.7
   t.adjust()
   assert.equal(t.zero,kind==='ok'?.045:0)
 }
})
test('forecast ignores evaluator labels and cannot turn pressure alone into movement',()=>{
 const {t,m,s}=hall(Forecast)
 for(let j=1;j<=10;j++){
   const ms=j*500
   const r=t.step(protect({ms,station:'room',sensorMs:ms,xy:[1,0],delta:[0,0],pressureMs:ms,pressure:1013*Math.exp(-.4*j/8434.5)},
     [...forbidden,'f','reference','floor','base','grid','bank','paid','i','height']))
   assert.equal(r.status,'mapped')
   assert.equal(s.bank,-1)
   assert.equal(t.cell,0)
 }
 assert.deepEqual(m.walked,[])
})
test('a second implementation shares the no-backtracking, no-teleport U-turn constraint',()=>{
 const {t,m,s,emit}=hall(Forecast)
 for(let j=1;j<=4;j++)emit(j*.6,.6)
 t.trail=[17,18,19,20,21]
 t.rescue=[17,18,19,20,21]
 const start=m.walked.length
 emit(1.8,-.6)
 assert.deepEqual(m.walked.slice(start),[15,14,13,12])
 assert.equal(t.cancels,1)
 assert.equal(s.bank,0)
 emit(1.2,-.6)
 assert.equal(s.bank,-1)
})
