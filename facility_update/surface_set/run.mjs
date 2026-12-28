import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {visitSet} from './adapter.mjs'
import {Consensus} from '../consensus/model.mjs'
import {oneTick} from '../height_hold/model.mjs'
import {replay} from '../route_evidence/stream.mjs'

export const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const {prior}=JSON.parse(readFileSync(new URL('../calibration.json',import.meta.url)))
const inc=(s,k,n=1)=>s[k]=(s[k]??0)+n
export function predict({map,grid,probe,cert,origin,observations},useHeight){
  const cls=useHeight?oneTick(grid,cert):Consensus
  return replay(cls,map,probe,prior,origin,observations)
}
function point(s,q,r){
  inc(s,'total')
  if(!r){inc(s,'noCabinReference');return}
  if(!q||q.pending||!q.point?.every(Number.isFinite)||q.floor==null){inc(s,'missing');return}
  if(q.paid!==r.paid)inc(s,'paidError')
  if(q.floor!==r.floor){inc(s,'wrongFloor');return}
  const d=Math.hypot(q.point[0]-r.point[0],q.point[2]-r.point[2])
  if(d<=3)inc(s,'hit3')
  if(d<=5)inc(s,'hit5')
  else inc(s,'far')
}
export function score(s,{events,truth},track) {
  assert.equal(track.length,truth.length)
  s.ticks??={};s.final??={}
  for(const [i,r] of truth.entries())point(s.ticks,track[i],r)
  point(s.final,track.at(-1),truth.at(-1))
  inc(s,'walks')
  const gate=events.find(e=>e.kind==='gate')
  const gates=track.flatMap((q,i)=>q.event?.kind==='gate'?[{e:q.event,i}]:[])
  if(gates.some(g=>g.i<gate.sample))inc(s,'earlyGate')
  if(gates.length===1&&gates[0].i>=gate.sample&&gates[0].e.bankIndex===gate.bankIndex&&
     gates[0].e.to.paid===true)inc(s,'singleEntryBank')
  const rides=events.filter(e=>e.kind==='elevator')
  const found=track.flatMap((q,i)=>q.event?.kind==='elevator'?[{e:q.event,i}]:[])
  if(!rides.length&&found.length)inc(s,'falseRide')
  if(rides.length&&rides.every(e=>e.link)){
    inc(s,'identifiedRideWalks')
    if(found.length===rides.length&&rides.every(({link,sample},i)=>
      found[i].i>=sample&&found[i].e.directionId===link.directionId))inc(s,'orderedRides')
  }
}
export async function run(ids,progress){
  const models={Consensus:{},materialConsensus:{},heightHold:{}}
  const adapter=await visitSet(root,row=>{
    const {mode,cert}=row
    const base=predict(row,false)
    score(models.Consensus[mode]??={},row,base)
    if(cert.tread||cert.local.length){
      score(models.materialConsensus[mode]??={},row,base)
      score(models.heightHold[mode]??={},row,predict(row,true))
    }
  },{ids,progress})
  return {synthetic:true,fieldWalks:0,perMode:1,adapter,models}
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  const ids=process.argv.slice(2)
  const out=await run(ids.length?ids:null,report=>{
    if(report.stations.visited%10===0)console.error(report.stations.visited,report.normal.walked,report.elevator.walked,report.failures)
  })
  if(!ids.length){
    assert.equal(out.adapter.stations.visited,99)
    writeFileSync(new URL('result.json',import.meta.url),JSON.stringify(out,null,2)+'\n')
  }
  console.log(JSON.stringify(out))
}
