// Audit only the no-pause turn: the legacy core scorer labels any rejoin,
// even one after physically retracing the flight, as falseReturn.
import {stations} from '../arrival/harness.mjs'
import {stimulus} from '../velocity/station.mjs'
import {distance} from '../arrival/scenes.mjs'
import {DelayedWalk} from './delayed.mjs'
import {restore,read,pin,here} from './cache.mjs'
import {replay} from './replay.mjs'
import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'

const original=read('report.json')
const report={synthetic:true,fieldVerified:false,source:{'report.json':pin('report.json'),'fold.mjs':pin('fold.mjs')},stations:{}}
for(const [f,h] of Object.entries(original.source))assert.equal(pin(f),h)
await stations((key,cfg,links)=>{
  const row=report.stations[key]={n:0,any:0,early:0,wrongFloor:0,home:0}
  for(const [i,link] of links.entries()){
    const input=stimulus(link,'fold')
    const data=restore(key,i,'fold',input.heading)
    const {output,diag}=replay(cfg,link.from,input.heading,DelayedWalk,data)
    const end=output.at(-1),rejoin=output.filter(o=>o.rejoined)
    const early=rejoin.some(o=>o.ms<(input.duration+4)*1000)
    row.n++
    row.any+=+!!rejoin.length
    row.early+=+early
    row.wrongFloor+=+!!diag.transitions.length
    row.home+=+(!diag.transitions.length&&!early&&rejoin.length===1&&end.status==='mapped'&&
      end.floor===link.from.floor&&distance(end.point,link.from.point)<=5)
  }
  const before=original.stations[key].fold.traverse
  assert.equal(row.n,before.n)
  assert.equal(row.any,before.falseReturn)
  assert.equal(row.wrongFloor,before.wrong)
})
if(process.argv.includes('--save'))writeFileSync(here('fold.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'})
else assert.deepEqual(report,read('fold.json'))
console.log(report.stations)
