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
const old=json(file('scores.json'))
assert.equal(stamp(manifest),old.input.manifest)
assert.equal(stamp(engine),old.input.engine)
for(const [k,v] of Object.entries(old.input.source))assert.equal(stamp(file(k)),v)
const {stages}=json(manifest)
const {StationSurface,offset}=await import(pathToFileURL(engine))
const result={source:{'scores.json':stamp(file('scores.json')),'detail.mjs':stamp(file('detail.mjs'))},stations:{},total:{}}

const dirs=[[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]]
const dx=Int8Array.from(dirs,d=>d[0]),dz=Int8Array.from(dirs,d=>d[1])
const startAt=(m,i)=>({i,point:m.xyz(i),paid:-1,transferred:false,arrived:false})
const permitted=(m,i,j)=>j>=0&&!m.blockers.has(j)&&(!m.manualRun?.[j]||m.manualRun[i])
function edge(m,i,d){
 const x=dx[d],z=dz[d],j=m.step(i,x,z)
 if(!permitted(m,i,j))return -1
 if(d>=4&&m.manualRun&&!m.manualRun[i]&&(m.manualRun[m.step(i,x,0)]||m.manualRun[m.step(i,0,z)]))return -1
 return j
}
function rejects(m,i,j,d){
 // field() looks up the tariff bit on the downstream side.
 if(d<4)return !!m.fare[4*j+(d^1)]
 const h=dx[d]>0?0:1,v=dz[d]>0?2:3
 const a=m.step(i,dx[d],0),b=m.step(i,0,dz[d])
 return !!(m.fare[4*a+(h^1)]||m.fare[4*j+(v^1)])&&!!(m.fare[4*b+(v^1)]||m.fare[4*j+(h^1)])
}
function ordinaryGate(m,id){
 const b=m.data.gates[id],[x,y,z]=b.lane,[u,v]=b.normal
 const at=d=>m.nearest([x+d*u,y,z+d*v],.34)
 const a=at(-.9),p=at(.9)
 if(a<0||p<0)return null
 const lo=y*1000-480,hi=y*1000+480,normal=m.field(p,true,lo,hi,true)
 if(normal[a]<0)return null
 let w=startAt(m,a),changed=0
 for(let k=0;k<200&&w.i!==p;k++){
   const i=w.i,j=normal[i]
   if(!permitted(m,i,j))return null
   const v=m.walk(w,m.cells[4*j]-m.cells[4*i],m.cells[4*j+1]-m.cells[4*i+1],m.pitch)
   if(v.i!==j)return null
   if(v.paid!==w.paid)changed++
   w=v
 }
 return w.i===p&&w.paid===id&&changed===1?{a,p,lo,hi}:null
}

function inspect(m,blocked,id){
 const n=m.data.count,parent=new Int32Array(n).fill(-1),q=new Int32Array(n)
   const anchor=ordinaryGate(m,id)
   if(!anchor)return {state:'notVerified'}
   const {a,p,lo,hi}=anchor

   const f=m.field(p,false,lo,hi,true)
   if(f[a]>=0)return {state:'open'}
   const x=m.cells[4*a],z=m.cells[4*a+1],range=12/m.pitch
   let end=1;q[0]=a;parent[a]=a
   loop:for(let k=0;k<end;k++){
    const i=q[k]
    for(let d=0;d<8;d++){
     if(blocked[i]&(1<<d))continue
     const j=edge(m,i,d)
     if(j<0||parent[j]>=0||Math.abs(m.cells[4*j]-x)>range||Math.abs(m.cells[4*j+1]-z)>range)continue
     const h=m.cells[4*j+2]
     if(h<lo||h>hi||Math.abs(h-m.cells[4*i+2])>65)continue
     parent[j]=i;q[end++]=j
     if(j===p)break loop
    }
   }
   const v=replay(m,parent,p,f)
   if(!v?.ok)return {state:v?'replayFailed':'closed'}
   return {state:'leak',via:cause(m,parent,p,f).index,type:v.mismatch}
}

// Diagnostic categories only. Do not save any point, menu, gate or path.
function cause(m,parent,goal,field){
 let j=goal
 while(parent[j]!==j&&field[parent[j]]>=0)j=parent[j]
 return classify(m,parent[j],j)
}
function classify(m,i,j){
 const a=m.xyz(i),b=m.xyz(j)
 let why='unassigned',index=-1
 for(const g of m.data.gates){
    const [d,u]=offset(a,g),[e,v]=offset(b,g)
    if(d>=0||e<0)continue
    const lateral=u+(v-u)*(-d/(e-d))
    const ends=[offset(g.a,g)[1],offset(g.b,g)[1],0]
    const z=Math.min(...ends)-lateral,w=lateral-Math.max(...ends)
    if(Math.max(z,w)>.25||Math.min(Math.abs(a[1]-g.lane[1]),Math.abs(b[1]-g.lane[1]))>.45)continue
    index=m.data.gates.indexOf(g)
    if(Math.max(z,w)>.03)why='endpoint'
    else if(Math.max(Math.abs(a[1]-g.lane[1]),Math.abs(b[1]-g.lane[1]))>.32)why='height'
    else if(Math.max(Math.abs(a[0]-g.lane[0]),Math.abs(a[2]-g.lane[2]))>10)why='range'
    else if(g.readerGaps)why='readers'
    else if(g.posts)why='posts'
    else why='spacing'
    break
 }
 return {why,index}
}
function details(m,menu){
 const {blocked,stats}=scan(m,offset)
 const banks=m.data.gates.map((g,index)=>({index,id:g.id??null,body:g.body!==undefined,
   posts:!!g.posts,range:0,endpoint:0,height:0,readers:0,spacing:0,postMiss:0,
   axial:0,diagonal:0,menus:0,local:null}))
 for(let i=0;i<m.data.count;i++){
   const f=4*i
   if(!(m.fare[f]||m.fare[f+1]||m.fare[f+2]||m.fare[f+3])){
     let nearby=false
     for(let d=0;d<4;d++){
       const t=4*m.links[f+d]
       if(t>=0&&(m.fare[t]||m.fare[t+1]||m.fare[t+2]||m.fare[t+3])){nearby=true;break}
     }
     if(!nearby)continue
   }
   for(let dir=0;dir<8;dir++){
     const j=edge(m,i,dir)
     if(j<0||!rejects(m,i,j,dir))continue
     const {index,why}=classify(m,i,j)
     if(index<0)continue
     const w=m.walk(startAt(m,i),dx[dir],dz[dir],m.pitch*(dir<4?1:Math.SQRT2))
     if(w.i!==j||w.paid!==-1)continue
     const entry=banks[index]
     entry[dir<4?'axial':'diagonal']++
     entry[why==='posts'?'postMiss':why]++
   }
 }
 for(const bank of banks)bank.local=inspect(m,blocked,bank.index)
 const r={menus:menu.length,distinctStarts:0,distinctTargets:0,reachable:0,confirmed:0,affectedStarts:0,
          affectedTargets:0,attemptedSteps:0,openInBoth:0,replayFailed:0,axis:0,diagonal:0,other:0,
          endpoint:0,height:0,range:0,readers:0,posts:0,spacing:0,unassigned:0}
 const starts=new Map(),targets=new Map(),affectedStarts=new Set(),affectedTargets=new Set()
 for(const {id} of menu){
   const route=m.data.routes[id]
   const a=m.nearest(route.start),p=m.nearest(route.target)
   assert(a>=0&&p>=0)
   if(!starts.has(a))starts.set(a,[])
   starts.get(a).push(p)
   if(!targets.has(p))targets.set(p,null)
 }
 r.distinctStarts=starts.size;r.distinctTargets=targets.size
 for(const [a,goals] of starts){
   const {parent}=flood(m,blocked,[a])
   for(const p of goals){
     if(parent[p]<0)continue
     r.reachable++
     if(targets.get(p)===null)targets.set(p,m.field(p))
     const field=targets.get(p)
     const v=replay(m,parent,p,field)
     if(!v?.ok){r.replayFailed++;continue}
     assert.equal(v.start,a)
     r.attemptedSteps+=v.steps
     if(v.fieldAllows){r.openInBoth++;continue}
     r.confirmed++;r[v.mismatch]++
     affectedStarts.add(a);affectedTargets.add(p)
     const {index,why}=cause(m,parent,p,field)
     r[why]++
     if(index>=0)banks[index].menus++
   }
 }
 r.affectedStarts=affectedStarts.size;r.affectedTargets=affectedTargets.size
 return {row:r,stats,side:local(m,blocked),banks}
}
try{
 for(const st of app.locations.filter(s=>old.stations[s.id]?.stats.potential)){
   const prior=old.stations[st.id],stage=stages[st.id]
   const env={...app,StationSurface,path:(p,...a)=>stage&&p==='public/line1-physical'?resolve(dir,stage[0],...a):app.path(p,...a)}
   const {map,digest}=layers(env,st)
   assert.equal(digest,prior.digest)
   const menu=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding?.mode==='normal')
   const {row,stats,side,banks}=details(map,menu)
   assert.equal(row.menus,prior.stats.menus)
   assert.equal(row.distinctTargets,prior.stats.platforms)
   for(const [k,v] of Object.entries({...stats,...side}))assert.equal(v,prior.stats[k])
   result.stations[st.id]={row,banks}
   for(const [k,n] of Object.entries(row))result.total[k]=(result.total[k]??0)+n
   console.log(st.id,'menus',row.menus,'confirmed',row.confirmed,'targets',row.affectedTargets)
   if(st.id==='st-0158'){
     const spec=app.path('artifacts/line1/dec26/access/gate-only/walk.json')
     const data=json(spec)
     const clean=({gates,fareReturns,...rest})=>rest
     assert.deepEqual(clean(data),clean(map.data))
     const raw=readFileSync(app.path('public/line1-physical',st.id,'surface.bin'))
     const check=d=>details(new StationSurface(d,raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength)),menu)
     result.control={digest:stamp(spec),withoutRails:check({...data,fareReturns:[]}),withRails:check(data)}
     console.log('control',result.control.withoutRails.row.confirmed,result.control.withRails.row.confirmed)
   }
 }
 console.log(result.total)
 const out=file('detail.json')
 if(!existsSync(out)&&process.argv.includes('--write'))writeFileSync(out,JSON.stringify(result,null,2)+'\n',{flag:'wx'})
 else assert.deepEqual(result,json(out))
}finally{await app.close()}
