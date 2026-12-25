import {scan,local,flood,replay} from './core.mjs'
import {source,layers,hash,json} from '../station_system/source.mjs'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {resolve} from 'node:path'
import {pathToFileURL,fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
const file=f=>fileURLToPath(new URL(f,import.meta.url))
const stamp=p=>hash(readFileSync(p,'utf8').replaceAll('\r\n','\n'))
const app=await source(process.argv[2])
const dir=app.path('artifacts/line1/dec25')
const manifest=resolve(dir,'pc-gates/manifest.json'),engine=resolve(dir,'pc-check/final.ts')
const refs=json(file('../sample_recovery/edges.json')).rows
const {stages,files}=json(manifest)
const {StationSurface,offset}=await import(pathToFileURL(engine))
const input={engine:stamp(engine),manifest:stamp(manifest),source:{}}
for(const k of ['core.mjs','run.mjs','PLAN.md','../station_system/source.mjs','../sample_recovery/edges.json'])input.source[k]=stamp(file(k))
const quick=process.argv.includes('--quick')
const result={input,stations:{},total:{}}
try{
 assert.equal(files['final.ts'],input.engine)
 assert.equal(input.engine,'d0146ea378d84edd6a62f0db46e39919be0787dc7297d589f5e409f006d50161')
 assert.equal(Object.keys(stages).length,4)
 const list=app.locations.filter(st=>st.key.startsWith('l1-'))
 assert.equal(list.length,102)
 for(const st of list){
  if(quick&&st.id!=='st-0158'&&!stages[st.id])continue
  const replacement=stages[st.id]
  const env={...app,StationSurface,path:(p,...a)=>replacement&&p==='public/line1-physical'?resolve(dir,replacement[0],...a):app.path(p,...a)}
  const {map:m,digest}=layers(env,st)
  assert.equal(digest,replacement?.[1]??refs.find(r=>r.id===st.id).digest)
  const active=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding?.mode==='normal')
  const entries=new Set(),goals=new Set(),pairs=new Set()
  for(const r of active){
    const route=m.data.routes[r.id]
    assert(route&&!route.stepFree&&!route.entryLift&&!route.lift)
    const i=m.nearest(route.start),j=m.nearest(route.target)
    assert(i>=0&&j>=0)
    entries.add(i);goals.add(j);pairs.add(i+'/'+j)
  }
  assert(active.length)
  const {blocked,stats}=scan(m,offset)
  const nearby=local(m,blocked)
  const {parent,visited}=flood(m,blocked,entries)
  const row={cells:m.data.count,menus:active.length,exits:entries.size,platforms:goals.size,
    ...stats,...nearby,visited,potential:0,confirmed:0,axis:0,diagonal:0,other:0,
    sameMenu:0,openInBoth:0,replayFailed:0,replaySteps:0}
  for(const target of goals){
    if(parent[target]<0)continue
    row.potential++
    const field=m.field(target)
    const v=replay(m,parent,target,field)
    if(!v?.ok){row.replayFailed++;continue}
    row.replaySteps+=v.steps
    if(v.fieldAllows){row.openInBoth++;continue}
    assert(v.mismatch)
    row.confirmed++;row[v.mismatch]++
    if(pairs.has(v.start+'/'+target))row.sameMenu++
  }
  result.stations[st.id]={digest,overlay:!!replacement,stats:row}
  for(const [k,n] of Object.entries(row))result.total[k]=(result.total[k]??0)+n
  if(quick||row.confirmed||row.sideLeaks||row.replayFailed||Object.keys(result.stations).length%10===0)
    console.log(Object.keys(result.stations).length,st.id,'local',row.sideLeaks,'end',row.confirmed,'open',row.openInBoth,'unconfirmed',row.replayFailed)
 }
 console.log(result.total)
 if(!quick){
   const out=file('scores.json')
   if(!existsSync(out)&&process.argv.includes('--write'))writeFileSync(out,JSON.stringify(result,null,2)+'\n',{flag:'wx'})
   else assert.deepEqual(result,json(out))
 }
}finally{await app.close()}
