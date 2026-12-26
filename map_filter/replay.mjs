// One record per child process, private stdin and stdout only. No labels.
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {decode} from '../stride_bridge/live.mjs'
import {graphAdapter} from './topology.mjs'
import {ParticleTracker} from './particles.mjs'
import {MotionInput} from './session.mjs'
import assert from 'node:assert/strict'

assert(!process.stdin.isTTY && !process.stdout.isTTY)
const raw=readFileSync(process.argv[2])
assert.equal(createHash('sha256').update(raw).digest('hex'),process.argv[3])
const {origin,heading,edges,ticks}=JSON.parse(readFileSync(0,'utf8'))
const sensor=new MotionInput(decode(raw),heading)
const adapter=graphAdapter(edges,origin)
const arms={primary:{seed:20261226},seed27:{seed:20261227},seed28:{seed:20261228},
            noResample:{seed:20261226,resample:false}}
const streams={},result={motion:[],arms:{}}
for(const [name,config] of Object.entries(arms)){
  streams[name]=new ParticleTracker(adapter,config)
  result.arms[name]={trace:[],sumESS:0,missingFrames:0,fast:0,refreshes:0}
}
for(const tick of ticks){
  const {ms,dx,dz,speed,heading}=sensor.step(tick)
  result.motion.push([speed,heading])
  for(const [name,pf] of Object.entries(streams)){
    const r=result.arms[name]
    const before=pf.current.point
    const p=pf.push(ms,dx,dz)
    if(!p.available){
      r.missingFrames++
      r.trace.push([null,null])
      continue
    }
    const [x,,z]=p.point
    const [,,x0,z0,x1,z1]=edges[p.cell]
    const t=p.along/Math.hypot(x1-x0,z1-z0)
    assert(t>=-1e-7&&t<=1+1e-7&&Math.hypot(x-x0-t*(x1-x0),z-z0-t*(z1-z0))<1e-6)
    r.trace.push([x,z])
    r.fast+=Number(Math.hypot(x-before[0],z-before[2])>.750001)
    r.sumESS+=p.ess
    r.refreshes=p.refreshes
  }
}
process.stdout.write(JSON.stringify(result))
