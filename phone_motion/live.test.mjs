import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {DeviceWalk} from './live.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
const weights=new TimeModel(JSON.parse(readFileSync(new URL('../temporal_vote/time.json',import.meta.url),'utf8')))
function create(){
 const unit={id:'here',floor:'1F',paid:false,point:[0,0,0],accepts:f=>f===1,
   move(x,z){this.point=[this.point[0]+x,0,this.point[2]+z];return Math.hypot(x,z)>.001}}
 const session={unit,heading:0,pace:{predict:()=>1.1},weights}
 return new DeviceWalk({station:'here',session,delayNs:1e7})
}
function feed(w,k,offset=0){
 const time=k*25e6+offset
 const out=[]
 for(const [channel,values] of [['rotation',[0,0,0]],['acc',[0,0,9.81+(k%2?-1:1)]],['gyro',[0,0,0]]])
  out.push(...w.push({station:'here',t_ns:time,recv_ns:time+5e6,channel,values}))
 return out
}

test('published after 10ms, no sample leaks from a future measurement',()=>{
 const w=create()
 for(let i=1;i<=20;i++)assert.deepEqual(feed(w,i),[])
 assert.deepEqual(w.flush(506e6),[])
 const event={station:'here',t_ns:508e6,recv_ns:509e6,channel:'acc',values:[0,0,30]}
 assert.deepEqual(w.push(event),[])
 const r=w.flush(510e6)
 assert.equal(r.length,1)
 assert.equal(r[0].ms,500)
 assert.equal(r[0].receivedNs,510e6)
 assert.equal(r[0].status,'mapped')
 assert.equal(w.walk.sensor.stream.a.at(-1).t,.5)
 assert.throws(()=>w.push(event))
 w.close()
 assert.throws(()=>w.flush(1050e6))
})

test('a single late callback emits all missing positions without walking',()=>{
 const w=create()
 for(let i=1;i<=20;i++)feed(w,i)
 w.flush(510e6)
 const rows=feed(w,1,2500e6)
 assert.equal(rows.length,4)
 assert.ok(rows.every(x=>x.status==='missing'&&x.step===0))
 for(let i=2;i<=20;i++)feed(w,i,2500e6)
 assert.equal(w.flush(3010e6)[0].motion,'moving')
 assert.throws(()=>w.flush(34000e6))
})

test('a wrong station and receipt reversal cannot reset an existing walk',()=>{
 const w=create()
 feed(w,1)
 assert.throws(()=>w.push({station:'elsewhere',channel:'gyro',values:[0,0,1],t_ns:6e8,recv_ns:6e8}))
 assert.throws(()=>w.flush(1))
 assert.equal(w.clock,30e6)
 assert.equal(w.flush(510e6)[0].status,'missing')
})
