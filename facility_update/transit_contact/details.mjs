// Diagnose failures only. Results never become graph arcs or accepted paths.
import assert from 'node:assert/strict'
import {existsSync,readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {extended} from '../maps/pc.mjs'
import {splitTransfer,compile} from '../transit_graph_audit/grid.mjs'
import {restore,conditions} from './contact.mjs'

const load=name=>JSON.parse(readFileSync(new URL(name,import.meta.url)))
const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const modes=[['baseline',65,300],['singleRiser',285,300],['uneven',285,1200],['otherHeight',285,Infinity]]
const bins=['height','singleRiser','uneven','otherHeight','separate']

// Only the two height constraints vary. No permission to cross a fare
// boundary, transfer line, floor, manual escalator or one-way edge.
export function reachable(ctx,i,step,rel){
  const {label,zone,g}=ctx,fares=zone(i),raw=g.floor(i),layer=label(i)
  const mm=a=>g.cells[4*a+2]
  const q=new Int32Array(g.data.count),seen=new Uint8Array(g.data.count)
  let len=1
  seen[i]=1;q[0]=i
  for(let j=0;j<len;j++){
    const a=q[j]
    for(let d=0;d<4;d++){
      const k=a*4+d,b=g.links[k],m=b*4+(d^1)
      if(b<0||seen[b]||g.links[m]!==a||g.blockers.has(b)||g.fare[k]||g.fare[m]||
         g.wrongWay?.[k]||g.wrongWay?.[m]||g.manualRun?.[b]||
         Math.abs(mm(b)-mm(a))>step||Math.abs(mm(b)-mm(i))>rel||
         g.floor(b)!==raw||label(b)!==layer||zone(b)!==fares)continue
      if(g.data.transfer&&splitTransfer(g.data.transfer,g.xyz(a),g.xyz(b)))continue
      seen[b]=1;q[len++]=b
    }
  }
  return seen
}

function held(g,c,m){
  const {added,witnesses}=restore(g,c)
  const ctx=conditions(g,c),updated=new Set(added.map(x=>x.r)),pending=new Map()
  const z=Object.fromEntries(bins.map(k=>[k,0]))
  for(const x of c.outcomes){
    if(x.reason!=='landing'||updated.has(x))continue
    const path=witnesses.get(x.item).stairs,side=x.before?path.at(-1):path[0]
    if(Math.abs(g.cells[4*side+2]-g.cells[4*x.k+2])>300){z.height++;continue}
    if(!pending.has(x.k))pending.set(x.k,[])
    pending.get(x.k).push(side)
  }
  for(const [start,items] of pending){
    let missing=items
    for(const [name,step,rel] of modes){
      if(!missing.length)break
      const test=reachable(ctx,start,step,rel)
      const left=missing.filter(i=>!test[i])
      if(name==='baseline')assert.equal(left.length,missing.length)
      else z[name]+=missing.length-left.length
      missing=left
    }
    z.separate+=missing.length
  }
  assert.equal(z.height,m.pairHeldHeight)
  assert.equal(Object.values(z).reduce((a,b)=>a+b,0),m.landing-m.landingConnected)
  return z
}
if(process.argv.includes('--details')){
  const reference=load('summary.json'),stations={}
  for(const [id,row] of Object.entries(reference.stations)){
    if(!row.m.pairHeldCorridor)continue
    for await(const _ of extended(root,id,(app,g,r)=>{
      const c=compile(app,g,r)
      stations[id]=held(g,c,row.m)
    })){}
  }
  const report={simulation:true,accepted:0,stations}
  const dest=new URL('details.json',import.meta.url)
  if(existsSync(dest))assert.deepEqual(load('details.json'),report)
  else writeFileSync(dest,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
  console.log(JSON.stringify(report))
}
