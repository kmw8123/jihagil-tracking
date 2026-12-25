import {hash,json,layers,source} from '../station_system/source.mjs'
import {local,label,version} from '../floor_sync/windows.mjs'
import {RestartSync} from '../floor_sync/pause.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {gap,cellSurface} from '../station_system/tracking.mjs'
import {resolve} from 'node:path'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
const file=p=>fileURLToPath(new URL(p,import.meta.url))
const reference=json(file('../floor_sync/pace.json'))
const samples=json(file('../floor_sync/isolated.json'))
const model=new TimeModel(json(file('../temporal_vote/time.json')))
assert.equal(hash(readFileSync(file('../floor_sync/pace.mjs'),'utf8').replaceAll('\r\n','\n')),reference.inputs['pace.mjs'])
const app=await source(process.argv[2])
const proofs={}
try{
const {StationNavigator}=await app.load('domain/physicalWalk')
for(const row of reference.stations){
  if([2,3,5,6,8].some(k=>row.counts['stride'+k]===row.n))continue
  const st=app.locations.find(s=>s.id===row.id)
  const {map,digest}=layers(app,st)
  const src=json(resolve(local(app),row.id+'.json'))
  assert(digest===src.digest&&version(app)===src.engine&&hash(JSON.stringify(src))===samples.stations.find(s=>s.id===row.id).source)
  for(const [index,q] of src.windows.entries()){
    const fault=rebuild(app,map,q)
    if(!fault?.failure)continue
    console.log(st.label,index,fault)
    const routes=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding?.mode==='normal')
    const candidates=[]
    const runs=[]
    for(const route of routes){
      const nav=new StationNavigator(map,map.data.routes[route.id])
      const trace=nav.routeFrom(nav.begin,30000)
      for(let pos=0;pos<trace.length;pos++){
        if(trace[pos]!==q.start)continue
        for(let a=1;a<=4;a++){
          if(q.ids[1]!==trace[pos+a])continue
          const at=q.ids.map((_,i)=>i?pos+a+4*(i-1):pos)
          at[at.length-1]=Math.min(at.at(-1),trace.length-1)
          if(at.some((v,i)=>trace[v]!==q.ids[i]))continue
          let w=nav.begin
          let ok=true
          for(let i=0;i<=at.at(-1);i++){
            if(i){
              const [x,,z]=map.xyz(trace[i])
              w=map.walk(w,x-w.point[0],z-w.point[2],gap(w.point,map.xyz(trace[i])))
              assert.equal(w.i,trace[i])
            }
            if(i===pos&&(w.paid!==q.bank||!!w.transferred!==q.transferred)){ok=false;break}
          }
          if(!ok||w.paid!==q.endBank||!!w.transferred!==q.endTransfer)continue
          const part=trace.slice(pos,at.at(-1)+1)
          const levels=part.map(i=>label(app,map,i))
          const n=levels.slice(1).filter((v,i)=>levels[i]!==v).length
          assert.equal(n,1)
          if(!candidates.some(c=>c.join()==part.join()))candidates.push(part)
          runs.push({trip:route.id,stops:part.length})
        }
      }
    }
    console.log('matches',runs.length,'variants',candidates.length)
    const report={id:row.id,index,fault,candidates,runs,source:hash(JSON.stringify(src))}
    const tgt=resolve(local(app),'rebuild-'+row.id+'-'+index+'.json')
    if(!existsSync(tgt))writeFileSync(tgt,JSON.stringify(report),{flag:'wx'})
    assert.deepEqual(json(tgt),report)
    assert.equal(candidates.length,1)
    const data=candidates[0]
    const checks={}
    for(const stride of [2,3,5,6,8]){
      const ids=data.filter((_,i)=>i%stride===0||i===data.length-1)
      checks['stride'+stride]=trial(app,map,q,ids,false,RestartSync)
    }
    proofs[row.id]={matches:runs.length,variants:candidates.length,points:data.length,checks}
    console.log(JSON.stringify(proofs[row.id]))
  }
}
assert.equal(Object.keys(proofs).length,reference.rebuildFailed)
const summary=file('recovery.json')
if(!existsSync(summary)&&process.argv.includes('--write'))writeFileSync(summary,JSON.stringify(proofs,null,2)+'\n',{flag:'wx'})
else assert.deepEqual(proofs,json(summary))
}finally{await app.close()}

function rebuild(app,m,q){
  let w={i:q.start,point:m.xyz(q.start),paid:q.bank,transferred:q.transferred,arrived:false}
  const ids=[w.i]
  for(const goal of q.ids.slice(1)){
    const end=m.xyz(goal)
    const part=(p,n)=>{
      if(p.i===goal)return []
      if(n===0||Math.abs(end[0]-p.point[0])+Math.abs(end[2]-p.point[2])>n*m.pitch+.001)return null
      for(const [x,z] of [[1,0],[-1,0],[0,1],[0,-1]]){
        const k=m.step(p.i,x,z)
        if(k<0)continue
        const a=m.walk(p,x,z,m.pitch)
        if(a.i!==k)continue
        const tail=part(a,n-1)
        if(tail)return [a,...tail]
      }
      return null
    }
    let path=null
    for(let n=0;n<=4&&!path;n++)path=part(w,n)
    if(!path)return {failure:'walk',anchor:ids.length}
    for(const k of path){w=k;ids.push(w.i)}
  }
  const f=ids.map(i=>label(app,m,i))
  if(f.filter((u,j)=>j&&u!==f[j-1]).length!==1||w.paid!==q.endBank||!!w.transferred!==q.endTransfer)return {failure:'different path',changes:f.filter((u,j)=>j&&u!==f[j-1]).length,bank:w.paid,endBank:q.endBank,change:!!w.transferred!==q.endTransfer}
  return ids
}

function trial(app,m,q,ids,hold,Type){
  const s=cellSurface(app,m,q.start,q.bank,q.transferred)
  const tracker=new Type(model,s,0,app,m)
  const stats={n:1,ticks:ids.length,resume:0,pending:0,wrong:0,pass3:0,pass5:0}
  let got
  for(let j=0;j<ids.length;j++){
    const p=m.xyz(ids[j])
    const [x,,z]=p,[x0,,z0]=m.xyz(ids[j?j-1:0])
    const level=label(app,m,ids[j])
    const signal=hold&&j>=q.t?label(app,m,ids.at(-1)):level
    const ms=500*j,before=s.point
    got=tracker.step({station:m.data.station,ms,sensorMs:ms,base:[x,z,signal],reference:signal,
      delta:[x-x0,z-z0],grid:j%2?null:{tick:j,candidates:[]}})
    assert(gap(before,s.point)<=1.50001)
    if(hold&&j>=q.t&&j<q.t+12)assert(gap(s.point,before)<.0001&&!got.approach)
    if(got.status!=='mapped')stats.pending++
    else if(!s.accepts(level))stats.wrong++
    else{
      if(gap(s.point,p)<=3)stats.pass3++
      if(gap(s.point,p)<=5)stats.pass5++
    }
  }
  stats.resume=Number(got.status==='mapped'&&s.accepts(label(app,m,ids.at(-1)))&&
    s.bank===q.endBank&&s.transferred===q.endTransfer&&gap(s.point,m.xyz(ids.at(-1)))<=1)
  return stats
}
