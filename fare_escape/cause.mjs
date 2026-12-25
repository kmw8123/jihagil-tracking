import {scan,local,flood,replay,dirs} from './core.mjs'
import {source,layers,hash,json} from '../station_system/source.mjs'
import {readFileSync,existsSync,writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {pathToFileURL,fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
const file=f=>fileURLToPath(new URL(f,import.meta.url))
const stamp=p=>hash(readFileSync(p,'utf8').replaceAll('\r\n','\n'))
const app=await source(process.argv[2])
const dir=app.path('artifacts/line1/dec25')
const manifest=resolve(dir,'pc-gates/manifest.json'),engine=resolve(dir,'pc-check/final.ts')
const old=json(file('scores.json')),detail=json(file('detail.json'))
assert.equal(stamp(manifest),old.input.manifest)
assert.equal(stamp(engine),old.input.engine)
for(const [k,v] of Object.entries({...old.input.source,...detail.source}))assert.equal(stamp(file(k)),v)
const {stages}=json(manifest)
const {StationSurface,offset}=await import(pathToFileURL(engine))
const result={source:{'scores.json':stamp(file('scores.json')),'detail.json':stamp(file('detail.json')),'cause.mjs':stamp(file('cause.mjs'))},stations:{}}

// Resolve an observed passage by independent checks on its local edge.
// Determine whether removing the scan radius alone would restore a valid
// reading in the specified lane. This does not alter any live movement.
function diagnose(m,i,j){
 const a=m.xyz(i),b=m.xyz(j)
 const dx=m.cells[4*j]-m.cells[4*i],dz=m.cells[4*j+1]-m.cells[4*i+1]
 const len=m.pitch*Math.hypot(dx,dz)
 const check=paid=>m.walk({i,point:a,paid,transferred:false,arrived:false},dx,dz,len)
 assert.equal(check(-1).paid,-1)
 for(const [index,g] of m.data.gates.entries()){
   const [d,u]=offset(a,g),[e,v]=offset(b,g)
   if((d<0)===(e<0))continue
   const side=u+(v-u)*(-d/(e-d))
   const ends=[offset(g.a,g)[1],offset(g.b,g)[1],0]
   const over=Math.max(Math.min(...ends)-side,side-Math.max(...ends))
   if(over>.25||Math.min(Math.abs(a[1]-g.lane[1]),Math.abs(b[1]-g.lane[1]))>.45)continue
   if(d>=0)return [index,check(0).paid===-1?'reverseReader':'reverseGap']
   const slot=g.body===undefined?Math.round(side/1.12):0
   const inside=g.readerGaps?g.readerGaps.some(([l,r])=>side>l&&side<r):
      g.posts?g.posts.some((l,k)=>side>l+.115&&side<g.posts[k+1]-.115):Math.abs(side-slot*1.12)<=(g.width??.84)/2
   if(over>.03)return [index,'span']
   if(!inside)return [index,g.posts?'postMask':g.readerGaps?'individualGap':g.body!==undefined?'singleWidth':'spacing']
   // Find the actual substep where the plane was crossed.
   const count=Math.ceil(len/(m.pitch*.34))
   let from=a
   for(let t=0;t<count;t++){
     const to=[from[0]+dx*m.pitch/count,t+.5>=count/2?b[1]:a[1],from[2]+dz*m.pitch/count]
     if(offset(from,g)[0]<0&&offset(to,g)[0]>=0){
       if(Math.max(Math.abs(a[1]-g.lane[1]),Math.abs(b[1]-g.lane[1]))>.32)return [index,'heightCheck']
       if(Math.abs(to[0]-g.lane[0])>10||Math.abs(to[2]-g.lane[2])>10)return [index,'rangeOnly']
     }
     from=to
   }
   return [index,'numeric']
 }
 return [-1,'unassigned']
}

function inspect(m,menu){
 const {blocked}=scan(m,offset),strict=blocked.slice()
 // Negative control. For an unpaid search only, close field-prohibited
 // transitions. This is a comparison mask, never a route or a wall patch.
 for(let i=0;i<m.data.count;i++){
   for(let d=0;d<4;d++){
     if(!m.fare[4*i+d])continue
     const j=m.links[4*i+d]
     if(j<0)continue
     strict[j]|=1<<(d^1)
     for(let k=4;k<8;k++){
       const [x,z]=dirs[k],a=m.links[4*i+(x<0?0:1)],b=m.links[4*i+(z<0?2:3)]
       for(const u of [i,j,a,b]){
         if(u<0)continue
         const v=m.step(u,x,z)
         if(v<0)continue
         const h=x>0?0:1,w=z>0?2:3
         const s=m.links[4*u+h],t=m.links[4*u+w]
         if((m.fare[4*s+(h^1)]||m.fare[4*v+(w^1)])&&(m.fare[4*t+(w^1)]||m.fare[4*v+(h^1)]))strict[u]|=1<<k
       }
     }
   }
 }
 const starts=new Map(),fields=new Map(),counts={},banks={}
 for(const {id} of menu){
   const route=m.data.routes[id],a=m.nearest(route.start),p=m.nearest(route.target)
   if(!starts.has(a))starts.set(a,[])
   starts.get(a).push(p)
 }
 for(const [a,goals] of starts){
   const {parent}=flood(m,blocked,[a])
   for(const p of goals){
     if(parent[p]<0)continue
     if(!fields.has(p))fields.set(p,m.field(p))
     const f=fields.get(p),v=replay(m,parent,p,f)
     assert(v.ok&&!v.fieldAllows)
     let j=p
     while(parent[j]!==j&&f[parent[j]]>=0)j=parent[j]
     const [index,reason]=diagnose(m,parent[j],j)
     counts[reason]=(counts[reason]??0)+1
     const bank=banks[index]??={}
     bank[reason]=(bank[reason]??0)+1
   }
 }
 const safe=flood(m,strict,[...starts.keys()])
 const remaining=[...fields.keys()].filter(p=>safe.parent[p]>=0).length
 return {counts,banks,remaining}
}
try{
 for(const st of app.locations.filter(s=>detail.stations[s.id])){
   const stage=stages[st.id]
   const env={...app,StationSurface,path:(p,...a)=>stage&&p==='public/line1-physical'?resolve(dir,stage[0],...a):app.path(p,...a)}
   const {map,digest}=layers(env,st)
   assert.equal(digest,old.stations[st.id].digest)
   const menu=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding?.mode==='normal')
   const v=inspect(map,menu)
   assert.equal(Object.values(v.counts).reduce((a,b)=>a+b,0),detail.stations[st.id].row.confirmed)
   result.stations[st.id]=v
   console.log(st.id,v)
   if(st.id==='st-0158'){
     const spec=app.path('artifacts/line1/dec26/access/gate-only/walk.json')
     assert.equal(stamp(spec),detail.control.digest)
     const raw=readFileSync(app.path('public/line1-physical',st.id,'surface.bin'))
     result.control=inspect(new StationSurface(json(spec),raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength)),menu)
     console.log('control',result.control)
   }
 }
 const out=file('cause.json')
 if(!existsSync(out)&&process.argv.includes('--write'))writeFileSync(out,JSON.stringify(result,null,2)+'\n',{flag:'wx'})
 else assert.deepEqual(result,json(out))
}finally{await app.close()}
