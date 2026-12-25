// Offline consistency check for the PC station simulator.
// Only counters, programme/map digests and station IDs leave this module.
import assert from 'node:assert/strict'
export const dirs=[[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]]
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
function touches(m,i,j,d){
 if(d<4)return !!(m.fare[4*i+d]||m.fare[4*j+(d^1)])
 const h=dx[d]>0?0:1,v=dz[d]>0?2:3
 const a=m.step(i,dx[d],0),b=m.step(i,0,dz[d])
 return rejects(m,i,a,h)||rejects(m,a,j,v)||rejects(m,i,b,v)||rejects(m,b,j,h)||
        !!(m.fare[4*i+h]||m.fare[4*i+v]||m.fare[4*a+v]||m.fare[4*b+h])
}
function positive(m,i,j,offset){
 const p=m.xyz(i),q=m.xyz(j)
 for(const b of m.data.gates){
   if(Math.min(Math.abs(p[1]-b.lane[1]),Math.abs(q[1]-b.lane[1]))>.40)continue
   const [a,l]=offset(p,b),[f,r]=offset(q,b)
   if(a>=0||f<0)continue
   const side=l+(r-l)*(-a/(f-a)),left=offset(b.a,b)[1],right=offset(b.b,b)[1]
   if(side>=Math.min(left,right)-.25&&side<=Math.max(left,right)+.25)return true
 }
 return false
}
export function scan(m,offset){
 const n=m.data.count,marked=new Uint8Array(n),blocked=new Uint8Array(n),list=[]
 const mark=i=>{if(i>=0&&!marked[i]){marked[i]=1;list.push(i)}}
 const c=m.cells,p=m.pitch
 // All origins that could cross the reader plane in a single axial
 // or diagonal step. Do not drop other floors by a source-height filter.
 for(const b of m.data.gates){
   const [x,,z]=b.lane,[u,v]=b.normal
   const width=p*(Math.abs(u)+Math.abs(v))+1e-6
   const end=m.afterRow(z+11)
   for(let i=m.firstRow(z-11);i<end;i++){
     const a=c[4*i]*p-x,k=c[4*i+1]*p-z
     if(Math.abs(a)<=11&&Math.abs(k)<=11&&Math.abs(a*u+k*v)<=width)mark(i)
   }
 }
 const r={near:0,fieldCuts:0,signedCuts:0,unpaidAxis:0,unpaidDiagonal:0,weakDiagonal:0,positiveCalls:0}
 // Include both endpoints of fare edges and the adjacent row/column
 // for diagonal moves, even if a boundary extends past a 10 m reader.
 for(let i=0;i<n;i++){
   const k=i*4,f=m.fare
   if(!(f[k]||f[k+1]||f[k+2]||f[k+3]))continue
   mark(i)
   for(let d=0;d<4;d++){
     const j=m.links[k+d]
     mark(j)
     if(f[k+d]&&j>=0)r.fieldCuts++
   }
 }
 r.near=list.length
 for(const i of list){
   if(m.blockers.has(i))continue
   const start=startAt(m,i)
   for(let d=0;d<8;d++){
     const j=edge(m,i,d)
     if(j<0)continue
     const w=m.walk(start,dx[d],dz[d],p*(d<4?1:Math.SQRT2))
     if(w.i!==j||w.paid!==-1)blocked[i]|=1<<d
     if(!touches(m,i,j,d)||!positive(m,i,j,offset))continue
     r.positiveCalls++
     const strict=rejects(m,i,j,d)
     if(strict)r.signedCuts++
     if(w.i!==j||w.paid!==-1)continue
     if(strict)r[d<4?'unpaidAxis':'unpaidDiagonal']++
     else if(d>=4)r.weakDiagonal++
   }
 }
 return {blocked,stats:r}
}

// All starts are already validated ordinary entrance cells. Shared search
// answers an existence question. A witness is replayed in continuous state.
export function flood(m,blocked,starts){
 const n=m.data.count,q=new Int32Array(n),parent=new Int32Array(n).fill(-1)
 let end=0
 for(const i of starts){
   assert(i>=0&&i<n&&!m.blockers.has(i))
   if(parent[i]<0){q[end++]=i;parent[i]=i}
 }
 for(let k=0;k<end;k++){
   const i=q[k]
   for(let d=0;d<8;d++){
     if(blocked[i]&(1<<d))continue
     const j=m.step(i,dx[d],dz[d])
     if(j<0||parent[j]>=0||!permitted(m,i,j))continue
     if(d>=4&&m.manualRun&&!m.manualRun[i]&&(m.manualRun[m.step(i,dx[d],0)]||m.manualRun[m.step(i,0,dz[d])]))continue
     parent[j]=i;q[end++]=j
   }
 }
 return {parent,visited:end}
}

export function replay(m,parent,target,field){
 if(parent[target]<0)return null
 const chain=[]
 let start=target
 while(parent[start]!==start){
   if(start<0||chain.length>parent.length)throw Error('invalid BFS tree')
   chain.push(start);start=parent[start]
 }
 let w=startAt(m,start),diag=false,mismatch=null
 for(const j of chain.reverse()){
   const i=w.i,x=m.cells[4*j]-m.cells[4*i],z=m.cells[4*j+1]-m.cells[4*i+1]
   if(!permitted(m,i,j)||m.step(i,x,z)!==j)return {ok:false}
   const v=m.walk(w,x,z,m.pitch*Math.hypot(x,z))
   if(v.i!==j||v.paid!==-1)return {ok:false}
   if(x&&z)diag=true
   if(field[i]<0&&field[j]>=0&&mismatch===null){
     const d=dirs.findIndex(([a,b])=>a===x&&b===z)
     mismatch=rejects(m,i,j,d)?(d<4?'axis':'diagonal'):'other'
   }
   w=v
 }
 return {ok:w.i===target&&w.paid===-1,start,steps:chain.length,diag,mismatch,fieldAllows:field[start]>=0}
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

export function local(m,blocked){
 const r={gates:m.data.gates.length,verified:0,alreadyOpen:0,sideLeaks:0,sideAxis:0,sideDiagonal:0,sideOther:0,sideReplayFailed:0}
 const n=m.data.count,parent=new Int32Array(n).fill(-1),q=new Int32Array(n)
 for(let id=0;id<m.data.gates.length;id++){
   const anchor=ordinaryGate(m,id)
   if(!anchor)continue
   const {a,p,lo,hi}=anchor
   r.verified++
   const f=m.field(p,false,lo,hi,true)
   if(f[a]>=0){r.alreadyOpen++;continue}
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
   if(v?.ok){
     r.sideLeaks++
     if(v.mismatch==='axis')r.sideAxis++
     else if(v.mismatch==='diagonal')r.sideDiagonal++
     else r.sideOther++
   }else if(v)r.sideReplayFailed++
   for(let k=0;k<end;k++)parent[q[k]]=-1
 }
 return r
}
