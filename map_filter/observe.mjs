// Post-hoc observer, no feedback. Receive one private development record.
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {decode} from '../stride_bridge/live.mjs'
import {graphAdapter} from './topology.mjs'
import {Session} from './session.mjs'

assert(!process.stdin.isTTY&&!process.stdout.isTTY)
const raw=readFileSync(process.argv[2])
assert.equal(createHash('sha256').update(raw).digest('hex'),process.argv[3])
const {origin,heading,edges,ticks}=JSON.parse(readFileSync(0,'utf8'))
const base=graphAdapter(edges,origin)
const xy=s=>[s.point[0],s.point[2]]
let proposals,goal
const adapter={
  start:base.start,
  advance(...args){
    const s=base.advance(...args)
    proposals.push(xy(s))
    return s
  },
  display(from,to,...rest){
    goal=xy(to)
    return base.display(from,to,...rest)
  }
}
const session=new Session({model:decode(raw),heading,adapter,seed:20261226})
const frames=[]
for(const tick of ticks){
  proposals=[]
  goal=null
  const r=session.step(tick)
  if(!r.available){frames.push(null);continue}
  const bank=session.map.bank.map(p=>xy(p.state))
  assert(proposals.length===0||proposals.length===96)
  frames.push([proposals.length?proposals:bank,goal,xy(r),bank])
}
process.stdout.write(JSON.stringify(frames))
