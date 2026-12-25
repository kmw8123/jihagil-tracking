// Diagnostic only. Small changes at a landing can be valid. Never relabel here.
import {hash,json,layers,source} from '../station_system/source.mjs'
import {levelCode} from '../station_system/tracking.mjs'
import {local,version} from '../floor_sync/windows.mjs'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
const path=f=>fileURLToPath(new URL(f,import.meta.url))
const app=await source(process.argv[2])
const stations=json(path('../station_system/coverage.json')).stations
const meta={engine:version(app),report:hash(readFileSync(path('edges.mjs'),'utf8').replaceAll('\r\n','\n')),total:{},rows:[]}
const evidence=[]
try{
 for(const st of app.locations.filter(s=>s.key.startsWith('l1-'))){
  const {map:m,digest}=layers(app,st)
  assert.equal(stations[st.id].digest,digest)
  const c=m.cells,h=i=>c[4*i+2]
  const f=new Int16Array(m.data.count)
  const code=m.data.levels.map(levelCode)
  const specific=['st-1821','st-0150','st-1032'].includes(st.id)
  for(let i=0;i<f.length;i++){
    const n=specific?levelCode(app.stationFloorLabel(st.id,m.floor(i),h(i)/1000,c[4*i+1]*m.pitch)):code[c[4*i+3]]
    assert(Number.isInteger(n))
    f[i]=n
  }
  const counts={adjacent:0,levels:0,flat:0,low:0,short:0,shortLow:0,shortFlat:0}
  const detail=[]
  for(let i=0;i<f.length;i++)for(const axis of [0,2]){
    const j=m.links[4*i+axis]
    if(j<0)continue
    const [u,v]=axis?[0,1]:[1,0]
    if(m.step(i,u,v)!==j&&m.step(j,-u,-v)!==i)continue
    counts.adjacent++
    if(f[i]===f[j])continue
    counts.levels++
    const d=Math.abs(h(i)-h(j))
    if(!d)counts.flat++
    if(d<=65)counts.low++
    let prev=i,next=j,n=0,forward=true,backward=true
    while(n<=4&&next>=0){
      forward=forward&&m.step(prev,u,v)===next
      backward=backward&&m.step(next,-u,-v)===prev
      if(f[next]!==f[j]){
        if((forward||backward)&&f[next]===f[i]){
          counts.short++
          const end=Math.abs(h(prev)-h(next))
          if(d<=65&&end<=65){
            counts.shortLow++
            if(!d&&!end)counts.shortFlat++
            detail.push({i,j,prev,next,n,d,end,forward,backward})
          }
        }
        break
      }
      prev=next;next=m.links[4*prev+axis];n++
    }
  }
  evidence.push({id:st.id,digest,detail})
  meta.rows.push({id:st.id,digest,...counts})
  for(const [k,v] of Object.entries(counts))meta.total[k]=(meta.total[k]??0)+v
  if(meta.rows.length%25===0)console.log(meta.rows.length)
 }
 assert.equal(meta.rows.length,102)
 console.log(meta.total,meta.rows.filter(r=>r.shortLow>0).length)
 console.log(meta.rows.sort((a,b)=>b.shortLow-a.shortLow).slice(0,14).map(r=>[r.id,r.shortLow,r.shortFlat]))
 meta.rows.sort((a,b)=>a.id.localeCompare(b.id))
 for(const [file,doc] of [[resolve(local(app),'boundaries.json'),evidence],[path('edges.json'),meta]]){
    if(!existsSync(file)&&process.argv.includes('--write'))writeFileSync(file,JSON.stringify(doc,null,2)+'\n',{flag:'wx'})
    else assert.deepEqual(doc,json(file))
 }
}finally{await app.close()}
