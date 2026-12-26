import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {decode} from '../stride_bridge/live.mjs'
import {graphAdapter} from './topology.mjs'
import {MotionInput} from './session.mjs'
import {ParticleTracker} from './particles.mjs'
import {choose} from './utility.mjs'

assert(!process.stdin.isTTY&&!process.stdout.isTTY)
const raw=readFileSync(process.argv[2])
assert.equal(createHash('sha256').update(raw).digest('hex'),process.argv[3])
const {origin,heading,edges,ticks}=JSON.parse(readFileSync(0,'utf8'))
const motion=new MotionInput(decode(raw),heading)
const tracker=new ParticleTracker(graphAdapter(edges,origin),{seed:20261226})
const viewer=graphAdapter(edges,origin)
let visible=viewer.start()
const control=[],candidate=[]
for(const tick of ticks){
  const {ms,dx,dz}=motion.step(tick)
  const r=tracker.push(ms,dx,dz)
  control.push(r.available?[r.point[0],r.point[2]]:[null,null])
  const prev=visible
  visible=prev&&r.available?choose(viewer,prev,tracker.bank,dx,dz):null
  if(visible){
     const [x,,z]=visible.point
     assert(Math.hypot(x-prev.point[0],z-prev.point[2])<=.750001)
     if(dx===0&&dz===0)assert.deepEqual(visible,prev)
     candidate.push([x,z])
  }else candidate.push([null,null])
}
process.stdout.write(JSON.stringify({control,candidate}))
