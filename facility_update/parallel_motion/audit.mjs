import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {fullMap} from '../corridor_graph/map.mjs'
import {visitCore} from '../core_surface/dataset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {parallel} from '../approach_graph/offset.mjs'
import {Coupled,traversable} from './model.mjs'
import {distance} from '../surface.mjs'
const inc=(x,k)=>x[k]=(x[k]??0)+1
function reason(model,current,alive,{ms}){
  const b=current[1],f=model.last,y=model.hist[1]
  if(!alive[1])return 'noBeam'
  if(b.pending)return 'pending'
  if(ms-model.agree>8000)return 'oldAgreement'
  if(model.published.length!==y.length||model.published.some((id,i)=>y[i]!==id))return 'history'
  if(distance(f.point,b.point)>Math.min(5,(ms-f.ms)*.003))return 'distance'
  if(!traversable(f,b,model.probe))return 'passage'
  return 'ok'
}
export function audit(input,samples){
  const m=new Coupled(input)
  let first=null,firstAvailable=null,live=0
  for(const x of samples){
    const rows=m.filters.map(t=>t.step(x)),alive=m.filters.map(t=>!!t.beam.length)
    m.choose(x,rows,alive)
    if(alive[0])continue
    const why=reason(m,rows,alive,x)
    first??=why
    if(!rows[1].pending){
      firstAvailable??=why
      live++
    }
    if(!alive[1])break
  }
  return {first,firstAvailable,live}
}
const ledgers={}
const seen={}
await visitCore(row=>{
  const {origin,observations,mode,map,graph,probe}=row
  const key=map.key+'_'+mode,ref=seen[key]??=new Set()
  const token=JSON.stringify([origin,observations])
  if(ref.has(token))return
  const seq=ref.size
  ref.add(token)
  if(seq<8)return
  const seed=(seq<12?76003:88111)+seq*3+(mode==='stairs'?0:300)+(map.key==='ddp'?0:600)
  for(const sign of [-1,1]){
    const side=parallel(row,sign)
    assert.ok(side.changed)
    for(const [kind,walk] of Object.entries({centre:row,side})){
      const d=ledgers[(seq<12?'paired':'additional')+'_'+kind]??={runs:0,failed:0,first:{},firstAvailable:{},usable:0}
      ++d.runs
      const {first,firstAvailable,live}=audit({origin,graph,probe,prior},perturb(walk.observations,seed+ +(sign===1)))
      if(first){
        ++d.failed
        inc(d.first,first)
        inc(d.firstAvailable,firstAvailable??'never')
        d.usable+=+(live>0)
      }
    }
  }
},{limit:16,compileStation:fullMap,allow:k=>k!=='gangnam'})
for(const [k,v] of Object.entries(ledgers)){
  const [name,kind]=k.split('_')
  const r=JSON.parse(readFileSync(new URL(name+'.json',import.meta.url)))
  const arms=Object.keys(r.summary).filter(a=>a.endsWith(kind)).map(a=>r.summary[a])
  assert.equal(v.failed,arms.reduce((a,b)=>a+b.original.dead,0))
  assert.equal(v.runs,arms.reduce((a,b)=>a+b.runs,0))
}
writeFileSync(new URL('audit.json',import.meta.url),JSON.stringify({synthetic:true,fieldVerified:false,ledgers},null,2)+'\n',{flag:'wx'})
