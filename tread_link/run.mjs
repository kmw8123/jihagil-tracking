import {readFileSync,existsSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {hash,json,source,layers} from '../station_system/source.mjs'
import {trajectory,replay} from '../sample_recovery/journey.mjs'
import {version,label} from '../floor_sync/windows.mjs'
import {ConnectedWalk} from '../continuity/live.mjs'
import {RegisteredWalk,search,registered} from './live.mjs'
import assert from 'node:assert/strict'
const file=f=>fileURLToPath(new URL(f,import.meta.url))
const stamp=f=>hash(readFileSync(file(f),'utf8').replaceAll('\r\n','\n'))
const old=json(file('../continuity/cross.json'))
const input=json(file('../sample_recovery/edges.json'))
const report={source:{},stations:{}}
for(const f of ['live.mjs','run.mjs','PLAN.md','../continuity/live.mjs','../continuity/cross.json','../sample_recovery/journey.mjs'])report.source[f]=stamp(f)
assert.equal(report.source['../continuity/live.mjs'],'8a4f373b0a8d5732d0d7bbbaf2764f9a4805e3c883e74d007bc3f34fe490580d')
const app=await source(process.argv[2])
try{
 const {StationNavigator:Nav}=await app.load('domain/physicalWalk')
 assert.equal(version(app),input.engine)
 for(const st of app.locations.filter(s=>s.key.startsWith('l1-'))){
   const id=st.id
   const w=app.read('public/line1-physical',id,'walk.json')
   if(!w.exceptions?.length)continue
   const {map:m,digest}=layers(app,st)
   assert.equal(digest,input.rows.find(row=>row.id===id).digest)
   const env={app,map:m,Nav}
   const r=report.stations[id]={pairs:w.exceptions.length,graphBlocked:0,manual:0,invalid:0,passed:0,fare:0,notSelected:0}
   for(const [a,b] of w.exceptions)for(const [i,j] of [[a,b],[b,a]]){
     const p=m.xyz(i),q=m.xyz(j),u=m.cells[4*j]-m.cells[4*i],v=m.cells[4*j+1]-m.cells[4*i+1]
     assert(Math.abs(u)+Math.abs(v)===1)
     const c=m.step(i,u,v)
     if(c!==j){r.graphBlocked++;continue}
     if(m.manualRun?.[j]&&!m.manualRun[i]){r.manual++;continue}
     if(!registered(m,i,j)){r.invalid++;continue}
     const route=search(app,m,i,[q[0],q[2]],label(app,m,j),1)
     if(route[0]!==j){r.notSelected++;continue}
     const res=m.walk({point:p,i,paid:-1,arrived:false},u,v,m.pitch)
     assert.equal(res.i,j)
     if(res.paid!==-1)r.fare++
     r.passed++
   }
   const key=t=>hash('cross-1225/'+t.id)
   const menu=(await app.loadWalkRoutes(id)).filter(r=>r.boarding?.mode==='normal').sort((a,b)=>key(a)<key(b)?-1:key(a)>key(b)?1:0)[0]
   const t=trajectory(env,menu),seed=parseInt(hash(menu.id+'-transfer-2512').slice(0,8),16)
   r.prior=replay(env,t,seed,.36,0,ConnectedWalk)
   for(const [k,v] of Object.entries(r.prior))assert.equal(old.stations[id].after[k],v)
   r.next=replay(env,t,seed,.36,0,RegisteredWalk)
   console.log(st.label,r.pairs,r.passed,r.prior.joint5,r.next.joint5,r.next.ticks,r.next.end)
 }
 assert.equal(Object.keys(report.stations).length,7)
 const target=file('report.json')
 if(!existsSync(target)&&process.argv.includes('--write'))writeFileSync(target,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
 else assert.deepEqual(report,json(target))
}finally{await app.close()}
