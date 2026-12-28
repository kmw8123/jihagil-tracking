import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {root} from '../surface_set/run.mjs'
import {visitSet} from '../surface_set/adapter.mjs'
import {perturb,prior,sum} from '../floor_bank/experiment.mjs'
import {terrain} from '../terrain/model.mjs'
import {grade,paired} from '../terrain/measure.mjs'
import {replay as base} from '../exit_confirm/model.mjs'
import {contact,replay as slide} from '../contact/model.mjs'
import {Retrace} from '../retrace/model.mjs'

export function continued(input,factory){
  const t=new Retrace(input,factory)
  return input.observations.map(s=>t.step(s))
}

export function stopBefore(rows,n){
  assert.ok(n>0&&n<rows.length)
  const prefix=rows.slice(0,n)
  for(let i=0;i<10;i++)prefix.push({ms:prefix.length*500,delta:[0,0],pressure:prefix.at(-1).pressure})
  return prefix
}

export function sample(block){
  const seen=new Set(),selected=[]
  const id=r=>JSON.stringify([r.origin,r.observations])
  const groups=['normal','elevator'].map(m=>block.filter(r=>r.mode===m)).filter(g=>g.length)
  for(const g of groups)seen.add(id(g[0]))
  for(const g of groups){
    const row=g.find(r=>!seen.has(id(r)))
    if(!row)continue
    seen.add(id(row));selected.push(row)
  }
  return selected
}

const methods={base:x=>base(x,true).confirmed,slide:x=>slide(x).path,
  retrace:x=>continued(x,terrain),joint:x=>continued(x,contact)}
export async function run(log=()=>{}){
  const totals={},comparison={},stop={},scope={visited:0,withCases:0,normal:0,elevator:0}
  let n=0,checks=0,block=[]
  const a=await visitSet(root,row=>{block.push(row)},{perMode:5,progress:q=>{
    scope.visited++
    const selected=sample(block)
    if(selected.length)scope.withCases++
    for(const row of selected){
      const {grid,map,probe,origin,mode}=row
      scope[mode]++
      const observations=perturb(row.observations,4001+n++)
      const input={grid,map,probe,origin,prior,observations}
      const at=row.events.find(e=>e.kind==='gate').sample
      const cut={...input,observations:stopBefore(observations,at)}
      let first,left
      for(const [name,predict] of Object.entries(methods)){
        const path=predict(input)
        const other=predict(cut)
        assert.deepEqual(other.slice(0,at),path.slice(0,at))
        checks++
        const last=other.at(-1),wrongGate=other.some(p=>p.event?.kind==='gate')
        const paid=other.some(p=>!p.pending&&p.paid)
        const stats=grade(row,path)
        const k=name+'_'+mode
        sum(stop,k,{cases:1,wrongGate:+wrongGate,paid:+paid,error:+(wrongGate||paid),pending:+!!last.pending,
          clearEnd:+(!last.pending&&!paid&&!wrongGate)})
        sum(totals,k,stats)
        if(!first){first=path;left=stats;continue}
        const d=paired(row.truth,first,path)
        assert.equal(stats.hit5-left.hit5,d.gained-d.lost)
        sum(comparison,k,{...d,improved:+(stats.hit5>left.hit5),worse:+(stats.hit5<left.hit5)})
      }
    }
    if(scope.visited%10===0)log([scope.visited,n])
    block=[]
  }})
  assert.equal(a.stations.visited,99)
  assert.equal(scope.visited,99)
  assert.equal(n*4,checks)
  return {synthetic:true,fieldVerified:false,seedStart:4001,n,checks,scope,totals,comparison,stop}
}
if(process.argv.includes('--next-paths')){
  const r=await run(p=>console.log(...p))
  writeFileSync(new URL('summary.json',import.meta.url),JSON.stringify(r,null,2)+'\n',{flag:'wx'})
  console.log(r.scope,r.checks)
  for(const [k,x] of Object.entries(r.totals))console.log(k,x.hit5,x.fullEnd,x.gateEarly,x.rideEarly,r.stop[k])
}
