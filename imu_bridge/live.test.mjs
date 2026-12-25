import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {InputStream} from './input.mjs'
import {Displacement,WalkSession} from './live.mjs'
import {TimeModel} from '../temporal_live/live.mjs'

const weights=new TimeModel(JSON.parse(readFileSync(new URL('../temporal_vote/time.json',import.meta.url),'utf8')))
const near=(x,z)=>assert.ok(Math.abs(x-z)<1e-6)
const speed={predict:x=>{assert.equal(x.length,24);assert.ok(x.every(Number.isFinite));return 1.1}}
const makeUnit=()=>({id:'station',point:[12,0,-6],floor:'1F',paid:false,
 accepts:f=>f===1,
 move(x,z){this.point=[this.point[0]+x,0,this.point[2]+z];return Math.hypot(x,z)>.001}})
function packet(i,moving=true,turn=0){
 const seconds=i*.25
 const out={station:'station',seconds,accel:[],gyro:[],gravity:[],pressure:[[seconds,1013.2]]}
 for(let j=1;j<=10;j++){
    const t=(10*i-10+j)/40
    out.accel.push([t,0,0,9.81+(moving?(j%2?1:-1):0)])
    out.gravity.push([t,0,0,9.81])
    out.gyro.push([t,0,0,turn])
 }
 return out
}

test('sensor clock is atomic and gravity must precede the angular sample',()=>{
 const s=new InputStream(0)
 assert.throws(()=>s.step({...packet(1),gyro:[[.251,0,0,1]]}))
 assert.throws(()=>s.step({...packet(1),gravity:[[.2,0,0,1],[.1,0,0,1]]}))
 assert.equal(s.k,0)
 const a=s.step({...packet(1),gyro:[[.21,0,0,1]],gravity:[[.22,0,0,9.81]]})
 assert.equal(a.ok,false)
 assert.equal(a.heading,null)
 assert.throws(()=>s.step(packet(1)))
 const b=s.step(packet(2,true,1))
 near(b.heading,-.29)
 assert.ok(b.ok)
 assert.equal(b.x.length,24)
 assert.throws(()=>new InputStream(NaN))
})

test('pressure in Pa, future observations and old samples are rejected before increment',()=>{
 const u=new Displacement(speed,0)
 for(const pair of [[.26,1013],[.22,101300],[-.1,1013],[.2,null]])
   assert.throws(()=>u.step({...packet(1),pressure:[pair]}))
 assert.equal(u.step(packet(1)),null)
 assert.throws(()=>u.step({...packet(2),pressure:[[.25,1013]]}))
 const result=u.step({...packet(2),pressure:[]})
 assert.equal(result.pressureMs,250)
 assert.equal(result.pressure,1013.2)
 assert.equal(result.ms,500)
 near(result.delta[0],.55)
})

test('both halves required, no backfill on recovery, heading points along +z',()=>{
 const u=new Displacement(speed,Math.PI/2)
 u.step(packet(1))
 const missing=u.step({seconds:.5})
 assert.deepEqual(missing.delta,[0,0])
 assert.equal(missing.sensorMs,null)
 assert.equal(missing.pressure,null)
 u.step({seconds:.75})
 assert.equal(u.step(packet(4)).motion,'missing')
 u.step(packet(5))
 const r=u.step(packet(6))
 near(r.delta[0],0);near(r.delta[1],.55)
})

test('known start is fixed while stationary and on complete loss, then recovers',()=>{
 const unit=makeUnit()
 const w=new WalkSession({pace:speed,unit,weights,heading:0})
 for(const bad of [{station:'elsewhere'},{xy:[0,0]},{floor:'B1'},{target:[12,12]},{reference:-1},{route:[]}]){
   assert.throws(()=>w.step({...packet(1),...bad}))
 }
 for(let i=1;i<=8;i++){
    const r=w.step(packet(i,false))
    if(i%2===0)assert.equal(r.motion,'stopped')
    else assert.equal(r,null)
 }
 assert.deepEqual(unit.point,[12,0,-6])
 w.step(packet(9))
 const m=w.step(packet(10))
 assert.ok(m.step>.15)
 const prev=unit.point.slice()
 for(let i=11;i<=14;i++){
   const r=w.step({station:'station',seconds:i*.25})
   if(r)assert.equal(r.status,'missing')
 }
 assert.deepEqual(unit.point,prev)
 w.step(packet(15))
 const recovered=w.step(packet(16))
 assert.equal(recovered.motion,'moving')
 assert.equal(recovered.status,'mapped')
 assert.equal(recovered.fieldVerified,false)
 assert.ok(recovered.step>0&&recovered.step<.6)
})

test('retention remains bounded and a gap does not integrate old angular speed',()=>{
 const s=new InputStream(0)
 for(let i=1;i<=30;i++)s.step(packet(i))
 assert.ok(s.a.length<=166&&s.g.length<=65)
 for(let i=31;i<=80;i++)assert.equal(s.step({seconds:i*.25}).ok,false)
 near(s.step(packet(81,true,1)).heading,-.225)
})
