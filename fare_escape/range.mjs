import {scan,flood,replay,dirs} from './core.mjs'
import {source,layers,hash,json} from '../station_system/source.mjs'
import {readFileSync,existsSync,writeFileSync} from 'node:fs'
import {stripTypeScriptTypes} from 'node:module'
import {resolve} from 'node:path'
import {fileURLToPath,pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
const file=f=>fileURLToPath(new URL(f,import.meta.url))
const stamp=p=>hash(readFileSync(p,'utf8').replaceAll('\r\n','\n'))
const app=await source(process.argv[2])
const dir=app.path('artifacts/line1/dec25')
const engine=resolve(dir,'pc-check/final.ts')
const old=json(file('scores.json')),detail=json(file('detail.json')),cause=json(file('cause.json'))
assert.equal(stamp(engine),old.input.engine)
for(const [k,v] of Object.entries({...old.input.source,...detail.source,...cause.source}))assert.equal(stamp(file(k)),v)
// Counterfactual control only: keep height, direction, footprint and reader
// predicates identical. No writes to the source tree of the app.
const cut='||Math.abs(next[0]-b.lane[0])>10||Math.abs(next[2]-b.lane[2])>10'
const text=readFileSync(engine,'utf8')
assert.equal(text.split(cut).length,2)
const {StationSurface,offset}=await import(pathToFileURL(engine))
const revised=stripTypeScriptTypes(text.replace(cut,''))
const alt=await import('data:text/javascript;base64,'+Buffer.from(revised).toString('base64'))
const result={source:{'range.mjs':stamp(file('range.mjs')),'cause.json':stamp(file('cause.json'))},stations:{}}
function shadow(m,gates){
 const q=Object.create(m)
 q.data={...m.data,gates}
 return q
}
function edges(m,n){
 const seen=new Set(),gates=n.data.gates
 const masks=gates.map(g=>shadow(n,[g]))
 const changed={},slots=new Map()
 const totals={changed:0,forward:0,reverse:0,multiple:0,overwritten:0,unidentified:0}
 const c=m.cells,p=m.pitch
 // Enumerate a strip covering the actual line span, beyond the former box.
 for(const g of gates){
   const [x,y,z]=g.lane,[u,v]=g.normal
   const left=Math.min(offset(g.a,g)[1],offset(g.b,g)[1],0)
   const right=Math.max(offset(g.a,g)[1],offset(g.b,g)[1],0)
   const bound=Math.max(Math.abs(left),Math.abs(right))+2
   const end=n.afterRow(z+bound)
   for(let i=n.firstRow(z-bound);i<end;i++){
    const a=c[i*4]*p-x,b=c[i*4+1]*p-z
    if(Math.max(Math.abs(a),Math.abs(b))<10-2*p||Math.abs(u*a+v*b)>2*p||Math.abs(c[4*i+2]/1000-y)>1)continue
    if(v*a-u*b<left-1||v*a-u*b>right+1||seen.has(i))continue
    seen.add(i)
    for(const [dx,dz] of dirs){
      const j=m.step(i,dx,dz)
      if(j<0)continue
      const act=(s,paid)=>s.walk({i,point:s.xyz(i),paid,transferred:false,arrived:false},dx,dz,p*Math.hypot(dx,dz)).paid
      const a=act(m,-1),b=act(n,-1),c0=act(m,0),c1=act(n,0)
      if(a===b&&c0===c1)continue
      totals.changed++
      if(a>=0&&a!==b||c0<0&&c1>=0)totals.overwritten++
      const active=[]
      for(const [id,w] of masks.entries()){
        if(act(w,-1)>=0||act(w,0)<0)active.push(id)
      }
      if(!active.length){totals.unidentified++;continue}
      if(active.length>1)totals.multiple++
      const fwd=b>=0
      totals[fwd?'forward':'reverse']++
      const index=fwd?b:active[0],bank=gates[index]
      const rec=changed[index]??={forward:0,reverse:0,periodic:0,explicit:0,slots:0}
      rec[fwd?'forward':'reverse']++
      if(bank.readerGaps||bank.posts||bank.body!==undefined)rec.explicit++
      else{
        rec.periodic++
        const [d,l]=offset(m.xyz(i),bank),[e,r]=offset(m.xyz(j),bank)
        if(!slots.has(index))slots.set(index,new Set())
        slots.get(index).add(Math.round((l+(r-l)*(-d/(e-d)))/1.12))
        rec.slots=slots.get(index).size
      }
    }
   }
 }
 return {totals,changed}
}
function inspect(m,n,menu){
 const a=scan(m,offset),b=scan(n,offset),starts=new Map(),fields=new Map()
 for(const {id} of menu){
   const r=m.data.routes[id],i=m.nearest(r.start),j=m.nearest(r.target)
   if(!starts.has(i))starts.set(i,[])
   starts.get(i).push(j)
 }
 const row={menus:menu.length,before:0,oldPathCharged:0,stillReachable:0,newLeak:0}
 for(const [i,list] of starts){
   const p=flood(m,a.blocked,[i]).parent,q=flood(n,b.blocked,[i]).parent
   for(const j of list){
     if(p[j]<0&&q[j]<0)continue
     if(!fields.has(j))fields.set(j,m.field(j))
     const f=fields.get(j)
     if(p[j]>=0){
       assert(replay(m,p,j,f).ok)
       row.before++
       if(!replay(n,p,j,f).ok)row.oldPathCharged++
     }
     if(q[j]>=0){
       if(replay(n,q,j,f).ok){
         row.stillReachable++
         if(p[j]<0)row.newLeak++
       }
     }
   }
 }
 return {...row,...edges(m,n)}
}
try{
 for(const st of app.locations.filter(s=>cause.stations[s.id]?.counts.rangeOnly)){
   const {map:m,digest}=layers({...app,StationSurface},st)
   assert.equal(digest,old.stations[st.id].digest)
   const n=shadow(m,m.data.gates)
   n.walk=alt.StationSurface.prototype.walk
   const menu=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding?.mode==='normal')
   const v=inspect(m,n,menu)
   assert.equal(v.before,detail.stations[st.id].row.confirmed)
   result.stations[st.id]=v
   console.log(st.id,v)
 }
 const out=file('range.json')
 if(!existsSync(out)&&process.argv.includes('--write'))writeFileSync(out,JSON.stringify(result,null,2)+'\n',{flag:'wx'})
 else assert.deepEqual(result,json(out))
}finally{await app.close()}
