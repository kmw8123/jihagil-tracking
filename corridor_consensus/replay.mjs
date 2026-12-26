// In memory only. Same motion stream, no labels or evaluation schedule.
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {decode} from '../stride_bridge/live.mjs'
import {graphAdapter} from '../map_filter/topology.mjs'
import {ParticleTracker} from '../map_filter/particles.mjs'
import {MotionInput} from '../map_filter/session.mjs'
import {medoid,corridorDistance} from './center.mjs'

assert(!process.stdin.isTTY && !process.stdout.isTTY)
const model=readFileSync(process.argv[2])
assert.equal(createHash('sha256').update(model).digest('hex'),process.argv[3])
const input=JSON.parse(readFileSync(0,'utf8'))
assert.deepEqual(Object.keys(input).sort(),['edges','heading','origin','ticks'])
const {origin,heading,edges,ticks}=input
const map=graphAdapter(edges,origin), metric=corridorDistance(edges)
const sensor=new MotionInput(decode(model),heading)
const xy=s=>[s.point[0],s.point[2]]
const record=()=>({trace:[],fast:0,missingFrames:0,sumESS:0,refreshes:0})
const output={arms:{},diagnostics:[]}
function save(row,from,state,stationary) {
  if(!state||state.available===false){
    row.missingFrames++;row.trace.push([null,null]);return
  }
  const [,,x,z,X,Z]=edges[state.cell]
  const u=state.along/Math.hypot(X-x,Z-z)
  const [a,b]=xy(state)
  assert(u>=-1e-7 && u<=1+1e-7 && Math.hypot(a-x-u*(X-x),b-z-u*(Z-z))<1e-6)
  const gap=metric(from,state)
  assert(gap>=Math.hypot(a-from.point[0],b-from.point[2])-1e-6)
  if(stationary) assert(gap<1e-6)
  row.fast+=Number(gap>.750001)
  row.trace.push([a,b])
}
function filter(i){
  const log=output.arms['unit'+i]=record()
  let goal, before
  const hook={
    start:map.start,
    advance(...args){
      const s=map.advance(...args)
      if (i<3) before.push(xy(s))
      return s
    },
    display(from,to,...args){
      goal=to
      return map.display(from,to,...args)
    }
  }
  const tracker=new ParticleTracker(hook,{seed:20261226+i})
  return (ms,dx,dz)=>{
    before=[];goal=null
    const start=tracker.current
    const state=tracker.push(ms,dx,dz)
    save(log,start,state,Math.hypot(dx,dz)<=1e-8)
    if(!state.available)return null
    if(i<3 && !before.length) before=tracker.bank.map(p=>xy(p.state))
    if(i<3)assert(before.length===96)
    log.sumESS+=state.ess;log.refreshes=state.refreshes
    return {state,goal,before}
  }
}
const units=Array.from({length:9},(_,i)=>filter(i))
const groups=[0,3,6,9].map((i,k)=>({
  log:output.arms[k===3?'nine':'group'+k]=record(),
  from:map.start(), first:k===3?0:i, last:k===3?9:i+3
}))
for(const tick of ticks){
  const {ms,dx,dz}=sensor.step(tick)
  const p=units.map(f=>f(ms,dx,dz))
  let main
  for(const group of groups){
    const members=p.slice(group.first,group.last)
    const r=group.from && members.every(Boolean)
        ?medoid(members.map(t=>t.goal),group.from,metric):null
    const to=r?map.display(group.from,r.choice,dx,dz):null
    save(group.log,group.from,to,Math.hypot(dx,dz)<=1e-8)
    if(group===groups[0]) main=r
    group.from=to
  }
  output.diagnostics.push(main?{
    before:p.slice(0,3).map(r=>r.before), goals:p.slice(0,3).map(r=>xy(r.goal)),
    selected:xy(main.choice), width:main.width, debt:metric(p[0].goal,p[0].state),
    ess:p[0].state.ess
  }:null)
}
process.stdout.write(JSON.stringify(output))
