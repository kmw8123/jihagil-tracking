import {fileURLToPath} from 'node:url'
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {audit} from '../route_evidence/audit.mjs'
import {adaptWalk} from '../route_evidence/stream.mjs'
import {materials} from '../floor_labels/source.mjs'
import {observations as city} from '../consensus/city.mjs'
import {bank} from '../floor_bank/bank.mjs'
import {perturb,split,reverse,run,grade,sum,timing} from '../floor_bank/experiment.mjs'
import {thirds} from '../subcell/measure.mjs'
import {oneTick} from './model.mjs'

const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const old=JSON.parse(readFileSync(new URL('../subcell/rescue.json',import.meta.url)))
export async function measure(){
  const totals={},negative={},processing={},extra={},times={original:[],held:[]}
  await audit(root,t=>{
    const cert=materials(root,t.grid,t.map)
    const types={original:bank(t.grid,cert),held:oneTick(t.grid,cert)}
    const s=adaptWalk(t)
    function trial(k,t,u){
      const pair={}
      for(const [name,T] of Object.entries(types)){
        const track=run(T,t,u,times[name])
        const key=k+'_'+name
        const result=grade(t,u,track)
        sum(totals,key,result)
        pair[name]=result
        if(name==='held'){
          const first=track.findIndex(q=>q.grace)
          for(const [i,p] of track.entries())if(p.grace){
            assert.ok(p.pending&&!p.event&&!p.movement&&!track[i-1]?.grace)
          }
          sum(extra,k,{used:+(first>=0),exhausted:+track.some(q=>q.beam===0)})
          if(first>=0||k==='clean'){
            const observations=u.observations.slice(0,first>=0?first+1:Math.floor(track.length/2))
            assert.deepEqual(run(T,t,{...u,observations}),track.slice(0,observations.length))
          }
        }
      }
      sum(extra,k,{gained:+(!pair.original.pass&&pair.held.pass),lost:+(pair.original.pass&&!pair.held.pass)})
    }
    trial('clean',t,s)
    trial('drift',t,{...s,observations:city({truth:s.observations.map(r=>({step:r.delta,h:-8434.5*Math.log(r.pressure/1000)}))},'drift')})
    trial('split',t,split(s));trial('third',t,thirds(s))
    if(t.map.station==='st-1019'){
      const b=reverse(t)
      trial('reverse',b,adaptWalk(b))
    }
    for(let i=17;i<=48;i++)trial(i<=24?'fresh':i<=32?'new':'separate',t,{...s,observations:perturb(s.observations,i)})
    const at=s.reference.findIndex(i=>i!==null&&i>=t.gate)
    const before=s.observations.slice(0,at)
    for(let i=0;i<12;i++)before.push({ms:before.length*500,delta:[0,0],pressure:before.at(-1).pressure})
    for(const [k,observations] of Object.entries({before,
      missing:s.observations.map(o=>({...o,pressure:null})),
      inverted:s.observations.map(o=>({...o,pressure:1e6/o.pressure})),
      flat:s.observations.map(o=>({...o,pressure:1000}))})){
      for(const [name,T] of Object.entries(types)){
        const path=run(T,t,{...s,observations})
        sum(negative,k+'_'+name,{n:1,gate:+path.some(q=>q.event?.kind==='gate'),
                      level:+path.some(q=>q.movement||q.event&&q.event.kind!=='gate')})
      }
    }
  })
  for(const k of Object.keys(old.totals))if(k.endsWith('_original'))assert.deepEqual(totals[k],old.totals[k])
  for(const k of Object.keys(times))processing[k]=timing(times[k])
  return {development:true,measured:false,totals,negative,extra,processing}
}
if(process.argv.includes('--height-hold')){
  const out=await measure()
  writeFileSync(new URL('summary.json',import.meta.url),JSON.stringify(out,null,2)+'\n',{flag:'wx'})
  console.log(Object.entries(out.totals).map(([k,r])=>[k,r.pass,r.early,r.within]))
  console.log(out.negative,out.extra,out.processing)
}
