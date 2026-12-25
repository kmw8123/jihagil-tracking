import {Recovery,reversiblePrefix} from './live.mjs'
import assert from 'node:assert/strict'
import test from 'node:test'
import {readFileSync} from 'node:fs'
import {TimeModel} from '../temporal_live/live.mjs'
import {cellSurface} from '../station_system/tracking.mjs'


const weights=new TimeModel(JSON.parse(readFileSync(new URL('../temporal_vote/time.json',import.meta.url),'utf8')))
function protect(x,keys){
 for(const key of keys)Object.defineProperty(x,key,{get(){assert.fail('forbidden: '+key)}})
 return x
}
const forbidden=['route','routes','goal','destination','truth','intendedGate','target','navigator','labels']
const app=protect({stationFloorLabel:(_,f)=>f},forbidden)
function hall(Type=Recovery){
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
test('insufficient forward evidence leaves a directed entry reversible',()=>{
 const {m,t,s,emit}=hall()
 for(let i=4;i<20;i++)m.wrongWay[i*4+1]=1
 emit(.6,.6)
 assert.equal(t.cell,3)
 assert.equal(t.held,1)
 assert.equal(s.bank,-1)
 emit(0,-.6)
 assert.equal(t.cell,0)
 assert.deepEqual(m.walked,[1,2,3,2,1,0])
 assert.equal(t.longRepairs,0)
})
test('a walking user may enter a one-way area as the next measurement moves through it',()=>{
 const {m,t,emit}=hall()
 for(let i=4;i<20;i++)m.wrongWay[i*4+1]=1
 emit(.6,.6)
 emit(1.2,.6)
 assert.equal(t.cell,8)
 assert.equal(t.held,1)
 emit(.6,-.6)
 assert.equal(t.cell,8)
 assert.deepEqual(m.walked,[1,2,3,4,5,6,7,8])
})
test('the irreversible threshold is measured at the edge, not the final position',()=>{
 const {m}=hall()
 m.wrongWay[4*3+1]=1
 assert.equal(reversiblePrefix(m,0,[1,2,3,4],[.45,0]),2)
 assert.equal(reversiblePrefix(m,0,[1,2,3,4],[.7,0]),4)
 assert.equal(reversiblePrefix(m,0,[],[.15,0]),0)
 assert.equal(reversiblePrefix(m,0,[1,2],[.3,0]),2)
})
test('short observed steps recover only along free, ordinary, reciprocal floor cells',()=>{
 for(const kind of ['open','wall','direction','gate','manual','unknown','rise','weak','reverse']){
   const {m,t,s,emit}=hall()
   m.fare=new Uint8Array(4*m.data.count)
   if(kind==='wall')m.blockers.add(1)
   if(kind==='direction')m.wrongWay[5]=1
   if(kind==='gate')m.fare[0]=1
   if(kind==='manual')m.manualRun[1]=1
   if(kind==='unknown')m.floor=i=>i?'?':'B1'
   if(kind==='rise')m.cells[6]=80
   // A small but deliberate displacement conflicts with the noisier
   // instantaneous absolute fix. The internal goal still points forward.
   emit(kind==='reverse'?-1:-.32,kind==='weak'?.05:.13)
   const ok=Number(kind==='open')
   assert.equal(t.small,ok,kind)
   assert.equal(t.cell,ok,kind)
   assert.equal(s.bank,-1)
 }
})
test('neither an expired rescue nor pressure alone can move a stopped user',()=>{
 const {t,s,m,emit}=hall()
 emit(.6,.6)
 const before=s.point
 for(const gap of [false,true]){
   t.trail=[5,6,7]
   t.rescue=[5,6,7]
   const r=emit(30,gap?.6:0,!gap)
   if(gap)assert.equal(r.status,'missing')
   assert.deepEqual(t.trail,[])
   assert.deepEqual(t.rescue,[])
   assert.deepEqual(s.point,before)
 }
 assert.deepEqual(m.walked,[1,2,3,4])
 assert.equal(t.cell,4)
})
test('a reversal clears the previous plan, walking across a gate preserves its physical state',()=>{
 const {m,t,s,emit}=hall()
 for(let i=1;i<=4;i++)emit(.6*i,.6)
 assert.equal(s.bank,0)
 t.trail=[17,18,19]
 t.rescue=[17,18,19]
 emit(1.8,-.6)
 assert.equal(t.cell,12)
 assert.equal(s.bank,0)
 emit(1.2,-.6)
 assert.equal(t.cell,8)
 assert.equal(s.bank,-1)
 assert.deepEqual(m.walked.slice(-8),[15,14,13,12,11,10,9,8])
})
test('no extra motion across missing frames, inaccessible floors or an invalid timestamp',()=>{
 const {t,m,emit}=hall()
 assert.throws(()=>t.step({station:'room',ms:1000,sensorMs:1000,xy:[0,0],delta:[0,0]}))
 assert.equal(t.index,1)
 emit(.6,.6)
 for(let j=0;j<5;j++)assert.equal(emit(8,.6,false).status,'missing')
 m.cells[4*9+2]=400
 const before=m.walked.length
 emit(8,.6)
 assert(m.walked.length-before<=7)
 for(let j=0;j<8;j++)emit(8,.6)
 assert.equal(t.cell,8)
})

// A U-shaped dead end. To move 0.6 m across it the character first has to
// walk up a side 1.05 m, traverse a cross passage and walk back down.
test('bounded corner recovery takes physical steps and rejects an unpaid or restricted shortcut',()=>{
 for(const variant of ['open','fare','wall','manual','different','oneway']){
   const width=5,n=40,p=.15
   const m=protect({
     pitch:p,data:protect({station:'test',count:n,exceptions:[],gates:[]},forbidden),
     cells:new Int32Array(n*4),wrongWay:new Uint8Array(4*n),fare:new Uint8Array(4*n),
     blockers:new Set([1,6,11,16,21,26,31]),manualRun:new Uint8Array(n),
     xyz:i=>[i%width*p,0,Math.floor(i/width)*p],nearest:()=>0,
     step(i,u,v){
       const j=i+u+v*width
       if(j<0||j>=n||j%width!==i%width+u||this.blockers.has(j))return -1
       return variant==='oneway'&&i===36&&j===35?-1:j
     },
     floor:i=>variant==='different'&&i===36?'B2':'B1',
     walk(w,dx,dz){
       const j=this.step(w.i,Math.round(dx/p),Math.round(dz/p))
       assert(j>=0&&!this.blockers.has(j)&&!this.manualRun[j])
       return {...w,i:j,point:this.xyz(j)}
     }
   },forbidden)
   for(let j=0;j<n;j++){m.cells[4*j]=j%width;m.cells[4*j+1]=Math.floor(j/width)}
   if(variant==='wall')m.blockers.add(36)
   if(variant==='manual')m.manualRun[36]=1
   if(variant==='fare')m.fare[4*35]=1
   const s=cellSurface(app,m,0),t=new Recovery(weights,s,0,app,m)
   for(const ms of [0,500]){
     const d=ms?.60:0
     t.step({station:'test',ms,sensorMs:ms,xy:[d,0],delta:[d,0],pressure:1013,pressureMs:ms})
   }
   assert.equal(t.local,Number(variant==='open'),variant)
   assert.equal(t.cell,variant==='open'?35:0,variant)
   assert.equal(s.bank,-1)
 }
})

test('ongoing slope travel and oblique crossings do not trigger a new approach hold',()=>{
 const {m,t,emit}=hall()
 m.wrongWay[4*4+1]=1
 assert.equal(reversiblePrefix(m,0,[1,2,3,4],[.60,0],[.3,.3]),4)
 assert.equal(reversiblePrefix(m,0,[1,2,3,4],[.60,0],[.60,.02]),3)
 for(let j=1;j<6;j++)m.cells[4*j+2]=j*60
 assert.equal(reversiblePrefix(m,0,[1,2,3,4],[.60,0],[.60,.02]),4)
 emit(.6,.6)
 assert.equal(t.held,0)
 assert.equal(t.cell,4)
})
test('the recent map height history protects users moving along a sloped one-way corridor',()=>{
 const {m,t,emit}=hall()
 for(let i=1;i<15;i++)m.cells[4*i+2]=Math.min(i,4)*60
 m.wrongWay[4*8+1]=1
 emit(.6,.6)
 emit(1.2,.6)
 assert.equal(t.cell,8)
 assert.equal(t.held,0)
})
