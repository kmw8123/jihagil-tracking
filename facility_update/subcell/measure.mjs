import {fileURLToPath} from 'node:url'
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {audit} from '../route_evidence/audit.mjs'
import {adaptWalk} from '../route_evidence/stream.mjs'
import {materials} from '../floor_labels/source.mjs'
import {observations as city} from '../consensus/city.mjs'
import {bank} from '../floor_bank/bank.mjs'
import {perturb,split,reverse,run,grade,sum,timing} from '../floor_bank/experiment.mjs'
import {continuous} from './proposal.mjs'

const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const read=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)))
export function thirds(s){
  const observations=[],reference=[]
  for(const [i,o] of s.observations.entries()){
    const count=Math.hypot(...o.delta)>0?3:1
    for(let j=1;j<=count;j++){
      const pressure=j===count?o.pressure:o.pressure**(j/count)*s.observations[i-1].pressure**(1-j/count)
      observations.push({ms:observations.length*500,pressure,delta:o.delta.map(x=>x/count)})
      reference.push(j===count?s.reference[i]:null)
    }
  }
  return {...s,observations,reference}
}

export async function measure(second=false){
  const totals={},negative={},processing={},emptiness={}
  const times=second?{original:[],rescue:[]}:{original:[],continuous:[]}
  const old=read('../floor_bank/scores.json')
  await audit(root,t=>{
    const cert=materials(root,t.grid,t.map)
    const types={original:bank(t.grid,cert)}
    if(second)types.rescue=bank(t.grid,cert,undefined,continuous)
    else types.continuous=bank(t.grid,cert,continuous)
    const s=adaptWalk(t)
    function trial(k,t,u){
      for(const [name,T] of Object.entries(types)){
        const track=run(T,t,u,times[name])
        const key=k+'_'+name
        sum(totals,key,grade(t,u,track))
        const first=track.findIndex(x=>x.beam===0)
        sum(emptiness,key,{zero:+(first>=0),lostDuringMove:+(first>=0&&Math.hypot(...u.observations[first].delta)>0)})
        if(['third','split'].includes(k)){
          const observations=u.observations.slice(0,Math.floor(track.length/2))
          assert.deepEqual(run(T,t,{...u,observations}),track.slice(0,observations.length))
        }
      }
    }
    trial('clean',t,s)
    trial('drift',t,{...s,observations:city({truth:s.observations.map(r=>({step:r.delta,h:-8434.5*Math.log(r.pressure/1000)}))},'drift')})
    trial('split',t,split(s))
    trial('third',t,thirds(s))
    if(t.map.station==='st-1019'){
      const b=reverse(t)
      trial('reverse',b,adaptWalk(b))
    }
    for(let i=17;i<=24;i++)trial('fresh',t,{...s,observations:perturb(s.observations,i)})
    if(second)for(let i=25;i<=32;i++)trial('new',t,{...s,observations:perturb(s.observations,i)})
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
  for(const k of ['clean','drift','split','reverse'])assert.deepEqual(totals[k+'_original'],old.totals[k+'_multiple'])
  for(const k of Object.keys(times))processing[k]=timing(times[k])
  return {development:true,measured:false,totals,negative,emptiness,processing}
}
if(process.argv.includes('--subcell')||process.argv.includes('--rescue')){
  const second=process.argv.includes('--rescue')
  const out=await measure(second)
  const path=new URL(second?'rescue.json':'results.json',import.meta.url)
  writeFileSync(path,JSON.stringify(out,null,2)+'\n',{flag:'wx'})
  console.log(Object.entries(out.totals).map(([k,r])=>[k,r.pass,r.early,r.within,out.emptiness[k].zero]))
  console.log(out.negative,out.processing)
}
