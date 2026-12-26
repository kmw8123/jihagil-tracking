import {test} from 'node:test'
import assert from 'node:assert/strict'
import {randomSource,systematic,ParticleTracker} from './particles.mjs'
import {graphAdapter} from './topology.mjs'
import {Session,MotionInput} from './session.mjs'

const reverse=([a,b,x,z,X,Z])=>[b,a,X,Z,x,z]
const graph=(more=[],p=[0,0])=>graphAdapter(
  [[1,2,0,0,3,0],[2,3,3,0,3,4],...more].flatMap(e=>[e,reverse(e)]),p)
const run=(seed,doResample=true)=>{
 const f=new ParticleTracker(graph([[2,4,3,0,8,0]]),{seed,resample:doResample})
 const frames=[]
 for(let i=1;i<=28;i++)frames.push(f.push(i*250,i<=12?.25:0,i<=12?0:.25))
 return frames
}

test('seeded systematic selection excludes zero weight',()=>{
 const rng=randomSource(0)
 assert.deepEqual(systematic([0,0,1,0],rng),[2,2,2,2])
 assert.deepEqual(systematic([1,1,1,1],rng),[0,1,2,3])
 for(const a of [[],[0],[-1,2],[NaN],[Infinity]])assert.throws(()=>systematic(a,rng))
 for(const seed of [-1,1.1,4294967296])assert.throws(()=>randomSource(seed))
})
test('fork and right angle replay identically and stay on a connected edge',()=>{
 const frames=run(20261226)
 assert.deepEqual(frames,run(20261226))
 let x=0,z=0
 for(const f of frames){
   assert(f.available&&f.ess>0&&f.ess<=96.00001&&Math.abs(f.groupMass-1)<1e-8)
   assert(Math.abs(f.point[0]-3)<1e-8||Math.abs(f.point[2])<1e-8)
   assert(Math.hypot(f.point[0]-x,f.point[2]-z)<=.750001)
   x=f.point[0];z=f.point[2]
 }
 assert(frames.at(-1).refreshes>0)
 assert.equal(run(20261226,false).at(-1).refreshes,0)
})
test('a crossing with no shared vertex is not a portal',()=>{
 const extra=[[4,5,2,-1,2,1]]
 const g=graph(extra,[1.99,0]),h=graph(extra,[2,.01])
 assert.equal(g.display(g.start(),h.start(),.01,.01),null)
 assert.deepEqual(g.display(g.start(),h.start(),0,0),g.start())
 const via=graph(extra,[3,2])
 assert.deepEqual(g.display(g.start(),via.start(),.1,.2).point,[2.74,0,0])
 assert.throws(()=>graphAdapter([[0,1,0,0,1,2]],[0,0]))
 assert.throws(()=>graph([[1,3,2,0,3,4]]))
})
test('display follows arc length at a corner, even in reverse',()=>{
 const g=graph([],[2.75,0]),h=graph([],[3,2])
 const p=g.display(g.start(),h.start(),.25,.25)
 assert.deepEqual(p.point,[3,0,.5])
 assert.deepEqual(g.display(p,g.start(),-.25,-.25).point,[2.75,0,0])
})
test('duplicate time rejects, gaps and overspeed require anchoring, zero is a valid stop',()=>{
 for(const [ms,x,z] of [[500,0,0],[250,null,0],[250,.6,.6],[250,0,NaN]]){
   const f=new ParticleTracker(graph())
   assert.equal(f.push(ms,x,z).available,false)
   assert.equal(f.push(ms+250,.1,0).reason,'anchor-required')
 }
 const f=new ParticleTracker(graph())
 const p=f.push(250,.25,0)
 assert.throws(()=>f.push(250,0,0))
 assert.deepEqual(f.push(500,0,0).point,p.point)
})
test('different floor and gate groups cannot be averaged together',()=>{
 const base={level:1,paid:0,cell:1,point:[0,0,0]}
 let i=0
 const f=new ParticleTracker({
   start:()=>base,
   advance:(s,x,z)=>{
     const k=i++%4
     return {...s,level:k>1?1:2,paid:k===3?1:0,point:[x,k>1?0:4,z]}
   },
   display:(s,t)=>t
 })
 const p=f.push(250,.15,0)
 assert.equal(p.level,2)
 assert.equal(p.paid,0)
 assert.equal(p.point[1],4)
 assert(p.groupMass>.4&&p.groupMass<.6)
})
test('session consumes only the current batch, matches the split calls and rejects future samples',()=>{
 const model={predict:()=>1.1}
 const s=new Session({model,heading:0,adapter:graph()})
 const motion=new MotionInput(model,0),map=new ParticleTracker(graph())
 for(let i=1;i<=8;i++){
   const seconds=i*.25
   const times=Array.from({length:10},(_,j)=>seconds-(9-j)/40)
   const batch={seconds,accel:times.map((t,j)=>[t,0,0,9.81+Math.sin(j)]),
     gyro:times.map(t=>[t,0,0,0]),gravity:times.map(t=>[t,0,0,9.81])}
   const {ms,dx,dz}=motion.step(batch)
   const display=s.step(batch)
   assert(display.available)
   assert.deepEqual(display,map.push(ms,dx,dz))
 }
 assert.throws(()=>s.step({seconds:2.25,gyro:[[2.26,0,0,0]]}))
 assert.equal(s.step({seconds:2.25}).available,false)
})
