import {source,hash,layers,json} from '../station_system/source.mjs'
import {MapDisplay,cellSurface,gap} from '../station_system/tracking.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {label,version,local} from './windows.mjs'
import {FloorSync} from './adapter.mjs'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'

const file=p=>fileURLToPath(new URL(p,import.meta.url))
const model=new TimeModel(json(file('../temporal_vote/time.json')))
const inputs=['windows.mjs','extract.mjs','adapter.mjs','replay.mjs','../station_system/tracking.mjs',
 '../station_system/source.mjs','../temporal_input/stream.mjs','../temporal_live/live.mjs','../temporal_vote/time.json']
const signatures=()=>Object.fromEntries(inputs.map(p=>[p,hash(readFileSync(file(p),'utf8').replaceAll('\r\n','\n'))]))
const scenarios={onTime:0,early1:2,early2:4,late2:-4,wrong:99,gap:4}
const sum=(a,b)=>{for(const [k,v] of Object.entries(b))a[k]=(a[k]??0)+v;return a}

function evaluate(app,map,q,scenario){
  const lead=scenarios[scenario]
  const init=()=>cellSurface(app,map,q.start,q.bank,q.transferred)
  const plain=new MapDisplay(model,init(),0)
  const trial=new FloorSync(model,init(),0,app,map)
  const end=q.ids.at(-1)
  const goal=label(app,map,end)
  const stats={n:1,assists:0,old:0,trial:0,fixed:0,lost:0,badOld:0,badNew:0,missOld:0,missNew:0,
    payErrors:0,floorErrors:0,spatialErrors:0}
  const status=[]
  for(let j=0;j<q.ids.length;j++){
    const [x,,z]=map.xyz(q.ids[j])
    const [px,,pz]=map.xyz(q.ids[Math.max(j-1,0)])
    const floor=label(app,map,q.ids[j])
    const observed=scenario==='wrong'?(j>=q.t-4&&j<q.t?99:floor):
      label(app,map,q.ids[Math.max(0,Math.min(q.ids.length-1,j+lead))])
    const time=500*j
    const lost=scenario==='gap'&&(j===q.t-2||j===q.t-1)
    const frame={station:map.data.station,ms:time,sensorMs:lost?null:time,base:[x,z,observed],
      reference:observed,delta:[x-px,z-pz],grid:j%2?null:{tick:j,candidates:[]}}
    for(const [i,tracker] of [plain,trial].entries()){
      const s=tracker.surface
      const before=s.point
      const v=tracker.step(frame)
      status[i]=v.status
      assert(gap(s.point,before)<=1.50001)
      if(lost)assert.equal(v.status,'missing')
      if(v.approach)stats.assists++
      if(v.status!=='mapped')stats[i?'missNew':'missOld']++
      else if(!s.accepts(floor))stats[i?'badNew':'badOld']++
      if(scenario==='wrong'&&observed===99){
        assert(!v.approach&&v.status!=='mapped')
      }
    }
  }
  for(const [i,tracker] of [plain,trial].entries()){
    const s=tracker.surface
    const fare=s.bank===q.endBank&&s.transferred===q.endTransfer
    const layer=s.accepts(goal)
    const near=gap(s.point,map.xyz(end))<=1.0
    stats[i?'trial':'old']=Number(fare&&layer&&near&&status[i]==='mapped')
    if(i){
      stats.payErrors=Number(!fare)
      stats.floorErrors=Number(!layer)
      stats.spatialErrors=Number(!near)
    }
  }
  stats.fixed=Number(stats.old<stats.trial)
  stats.lost=Number(stats.old>stats.trial)
  return stats
}

const app=await source(process.argv[2])
const out={inputs:signatures(),engine:version(app),cases:{},total:{},stations:[]}
const rows=app.locations.filter(s=>s.key.startsWith('l1-'))
const partial=process.argv.includes('--preview')
try{
  for(const st of rows){
    const path=resolve(local(app),st.id+'.json')
    if(!existsSync(path)&&partial)continue
    const q=json(path)
    const {map,digest}=layers(app,st)
    assert(q.id===st.id&&q.digest===digest&&q.engine===out.engine)
    const data={id:st.id,count:q.windows.length,source:hash(JSON.stringify(q)),stats:q.stats,cases:{}}
    sum(out.total,{...q.stats,distinct:q.windows.length})
    for(const scenario of Object.keys(scenarios)){
      const c=data.cases[scenario]={}
      for(const example of q.windows)sum(c,evaluate(app,map,example,scenario))
      sum(out.cases[scenario]??={},c)
    }
    out.stations.push(data)
    if(partial&&out.stations.length===8)break
    if(out.stations.length%20===0)console.log('Stations',out.stations.length)
  }
  assert.deepEqual(out.inputs,signatures())
  console.log(out.total)
  console.table(out.cases)
  if(!partial){
    assert.equal(out.stations.length,102)
    assert.equal(out.total.normal,1987)
    const path=file('report.json')
    if(process.argv.includes('--write')&&!existsSync(path))writeFileSync(path,JSON.stringify(out,null,2)+'\n',{flag:'wx'})
    else assert.deepEqual(out,json(path))
  }
}finally{await app.close()}
