import {source,hash,json,layers} from '../station_system/source.mjs'
import {cellSurface,gap} from '../station_system/tracking.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {local,label,version} from '../floor_sync/windows.mjs'
import {RestartSync} from '../floor_sync/pause.mjs'
import {ObservedSurface} from './step.mjs'
import {readFileSync,existsSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'

const p=f=>fileURLToPath(new URL(f,import.meta.url))
const primary=json(p('../floor_sync/isolated.json')),extra=json(p('../floor_sync/additional.json'))
const model=new TimeModel(json(p('../temporal_vote/time.json')))
const files=['PLAN.md','step.mjs','run.mjs','../floor_sync/isolated.json','../floor_sync/additional.json',
  '../floor_sync/pace.json','../floor_sync/pause.mjs',...Object.keys(primary.inputs).map(v=>'../floor_sync/'+v)]
const versions=()=>Object.fromEntries(files.map(n=>[n,hash(readFileSync(p(n),'utf8').replaceAll('\r\n','\n'))]))
const modes=['onTime','early2','late2','gap','wrong','neighbor','noise','noiseLead','drift']
function random(seed){
  let n=seed>>>0
  return ()=>{n=(Math.imul(n,1664525)+1013904223)>>>0;return (n/4294967296)*2-1}
}
function test(app,map,q,mode,seed){
  const rng=random(seed)
  const raw=q.ids.map(id=>map.xyz(id)),f=q.ids.map(id=>label(app,map,id))
  const init=()=>cellSurface(app,map,q.start,q.bank,q.transferred)
  const trackers=[new RestartSync(model,init(),0,app,map),new ObservedSurface(model,init(),0,app,map)]
  const names=['prior','trial'],end=[]
  const r={n:1,ticks:f.length,prior:0,trial:0,extra:0,pairedWrong:0,approach:0,crossed:0}
  for(const k of names)for(const col of ['3','5','Wrong','Pending','BadFare'])r[k+col]=0
  const angle=rng()*Math.PI
  const drift=[Math.cos(angle),Math.sin(angle)]
  let nx=0,nz=0
  for(let j=0;j<f.length;j++){
    const [x,,z]=raw[j],[a,,b]=raw[j?j-1:0]
    let level=f[j],dx=x-a,dz=z-b
    if(['early2','noiseLead','gap'].includes(mode))level=f[Math.min(f.length-1,j+4)]
    if(mode==='late2')level=f[Math.max(0,j-4)]
    if(mode==='wrong'&&j>=q.t-4&&j<q.t)level=99
    if(mode==='neighbor'&&j===q.t-3)level=f[q.t-1]
    if(mode==='neighbor'&&j>=q.t-5&&j<q.t-3)level=f[q.t]
    if(j&&['noise','noiseLead','drift'].includes(mode)){
      nx=.84*nx+.36*rng();nz=.84*nz+.36*rng()
      const yaw=.22*rng(),scale=1+.14*rng()
      const u=scale*(dx*Math.cos(yaw)-dz*Math.sin(yaw))
      dz=scale*(dx*Math.sin(yaw)+dz*Math.cos(yaw))
      dx=u
    }
    const bump=mode==='drift'&&j?Math.max(0,1-Math.abs(j-q.t)/5)*1.8:0
    const ms=500*j,missing=mode==='gap'&&j>=q.t-2&&j<q.t
    const frame={station:map.data.station,ms,sensorMs:missing?null:ms,reference:level,
      base:[x+nx+bump*drift[0],z+nz+bump*drift[1],level],delta:[dx,dz],grid:j%2?null:{tick:j,candidates:[]}}
    const results=trackers.map(t=>t.step(frame))
    const s=trackers[0].surface,w=trackers[1].surface
    assert(gap(s.point,w.point)<1e-7&&s.floor===w.floor&&s.bank===w.bank&&s.transferred===w.transferred)
    if(results[0].status==='mapped')assert.equal(results[1].status,'mapped')
    for(const [i,row] of results.entries()){
      const k=names[i]
      const ok=row.status==='mapped'
      if(!ok)r[k+'Pending']++
      if(missing||level===99)assert(!ok)
      if(ok){
        if(!s.accepts(f[j]))r[k+'Wrong']++
        else{
          if(gap(row.point,raw[j])<=3)r[k+'3']++
          if(gap(row.point,raw[j])<=5)r[k+'5']++
        }
        if(row.source){
          assert.equal(i,1)
          r.extra++
          if(!s.accepts(f[j]))r.pairedWrong++
          if(row.source==='approaching')r.approach++
          else r.crossed++
        }
      }
      end[i]=ok
    }
  }
  for(const [i,t] of trackers.entries()){
    const s=t.surface,ok=s.bank===q.endBank&&s.transferred===q.endTransfer
    r[names[i]+'BadFare']=Number(!ok)
    r[names[i]]=Number(end[i]&&ok&&s.accepts(f.at(-1))&&gap(s.point,raw.at(-1))<=1)
  }
  return r
}
function add(a,b){for(const [k,v] of Object.entries(b))a[k]=(a[k]??0)+v}
const app=await source(process.argv[2])
const out={source:versions(),engine:version(app),total:{},kinds:{},stations:[]}
try{
  assert.equal(out.engine,primary.engine)
  for(const [key,value] of Object.entries(primary.inputs))assert.equal(out.source['../floor_sync/'+key],value)
  for(const [index,st] of primary.stations.entries()){
    const {map,digest}=layers(app,app.locations.find(k=>k.id===st.id))
    const record={id:st.id,n:0,results:{}}
    const localRow={}
    for(const [folder,ref] of [['',st],['extra',extra.stations.find(q=>q.id===st.id)]]){
      if(!ref)continue
      const q=json(resolve(local(app),folder,st.id+'.json'))
      if(!folder)assert.equal(q.digest,digest)
      assert.equal(hash(JSON.stringify(q)),ref.source)
      for(const [j,w] of q.windows.entries()){
        record.n++
        const k=out.kinds[w.reason??'isolated']??={}
        const seed=130128+index*1009+j+(folder?250000:0)
        for(const mode of modes){
          const r=test(app,map,w,mode,seed)
          add(localRow[mode]??={},r)
          add(k[mode]??={},r)
          add(out.total[mode]??={},r)
        }
      }
    }
    for(const [name,r] of Object.entries(localRow))
      record.results[name]=[r.ticks,r.prior5,r.trial5,r.pairedWrong,r.trial]
    out.stations.push(record)
    if(out.stations.length%20===0)console.log(out.stations.length)
  }
  assert.deepEqual(out.source,versions())
  for(const [mode,r] of Object.entries(out.total))
    console.log(mode,r.ticks,r.prior5,r.trial5,r.pairedWrong,r.trialWrong,r.trial)
  const target=p('report.json')
  if(!existsSync(target)&&process.argv.includes('--write'))writeFileSync(target,JSON.stringify(out,null,2)+'\n',{flag:'wx'})
  else assert.deepEqual(out,json(target))
}finally{await app.close()}
