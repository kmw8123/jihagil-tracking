import {source,hash,json,layers} from '../station_system/source.mjs'
import {cellSurface,gap} from '../station_system/tracking.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {local,label,version} from '../floor_sync/windows.mjs'
import {RestartSync} from '../floor_sync/pause.mjs'
import {ConfirmedCrossing} from './conservative.mjs'
import {ObservedSurface} from './step.mjs'
import {readFileSync,existsSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'

const path=f=>fileURLToPath(new URL(f,import.meta.url))
const base=json(path('report.json'))
const files=[...Object.keys(base.source),'report.json','CHECK.md','conservative.mjs','check.mjs']
const inputs=()=>Object.fromEntries(files.map(f=>[f,hash(readFileSync(path(f),'utf8').replaceAll('\r\n','\n'))]))
const model=new TimeModel(json(path('../temporal_vote/time.json')))
const data={source:inputs(),engine:base.engine,cases:{},total:0,byStation:{}}
const variants={prior:RestartSync,wide:ObservedSurface,matched:ConfirmedCrossing}
for(const [f,s] of Object.entries(base.source))assert.equal(data.source[f],s)
const app=await source(process.argv[2])
function test(map,q,seed,scale,lead,stats){
  const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2147483648-1}
  const states=Object.entries(variants).map(([k,Type])=>{
    const s=cellSurface(app,map,q.start,q.bank,q.transferred)
    const r=stats[k]??={ticks:0,pending:0,wrong:0,joint3:0,joint5:0,end:0,newWrong:0}
    return {s,k,r,tracker:new Type(model,s,0,app,map)}
  })
  let u=0,v=0
  const f=q.ids.map(i=>label(app,map,i))
  let last=map.xyz(q.start)
  for(let j=0;j<f.length;j++){
    const p=map.xyz(q.ids[j]),a=p[0]-last[0],b=p[2]-last[2]
    last=p
    let angle=0,factor=1
    if(j&&scale){
      u=.84*u+scale*rng();v=.84*v+scale*rng()
      angle=.22*rng();factor+=.14*rng()
    }
    const dx=factor*(a*Math.cos(angle)-b*Math.sin(angle)),dz=factor*(a*Math.sin(angle)+b*Math.cos(angle))
    const ms=j*500,g=f[Math.min(f.length-1,j+lead)]
    const frame={station:map.data.station,ms,sensorMs:ms,delta:[dx,dz],base:[p[0]+u,p[2]+v,g],
      reference:g,grid:j%2?null:{tick:j,candidates:[]}}
    for(const {s,k,r,tracker} of states){
      const y=tracker.step(frame)
      r.ticks++
      assert(s.floor===states[0].s.floor&&gap(s.point,states[0].s.point)<1.e-7&&s.bank===states[0].s.bank)
      if(y.status!=='mapped'){r.pending++;continue}
      if(k==='matched')assert.equal(y.source==='approaching',false)
      if(!s.accepts(f[j])){
        r.wrong++
        if(y.source)r.newWrong++
        continue
      }
      const d=gap(y.point,p)
      if(d<=3)r.joint3++
      if(d<=5)r.joint5++
      if(j===f.length-1&&d<=1&&s.bank===q.endBank&&s.transferred===q.endTransfer)r.end++
    }
  }
}
try{
  assert.equal(data.engine,version(app))
  for(const [i,st] of app.locations.filter(s=>s.key.startsWith('l1-')).entries()){
    const {map,digest}=layers(app,st)
    const dir=local(app)
    const primary=json(resolve(dir,st.id+'.json'))
    assert.equal(primary.digest,digest)
    const q=primary.windows.slice()
    if(primary.stats.short+primary.stats.nearby){
      const add=json(resolve(dir,'extra',st.id+'.json'))
      assert.equal(add.original,hash(JSON.stringify(primary)))
      q.push(...add.windows)
    }
    data.byStation[st.id]=q.length
    data.total+=q.length
    for(const [j,s] of q.entries())for(const scale of [0,.36,.72])for(const lead of [0,4]){
      test(map,s,8206193+3001*i+j,scale,lead,data.cases[scale+'-'+lead]??={})
    }
    if((i+1)%20===0)console.log(i+1)
  }
  assert.equal(data.total,1396)
  assert.deepEqual(data.source,inputs())
  for(const [k,r] of Object.entries(data.cases))console.log(k,...Object.values(r).map(s=>[s.joint5,s.newWrong,s.end]))
  const target=path('check.json')
  if(process.argv.includes('--write')&&!existsSync(target))writeFileSync(target,JSON.stringify(data,null,2)+'\n',{flag:'wx'})
  else assert.deepEqual(data,json(target))
}finally{await app.close()}
