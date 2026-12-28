import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {extended} from '../maps/pc.mjs'
import {compile} from './grid.mjs'
const parse=name=>JSON.parse(readFileSync(new URL(name,import.meta.url)))
const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const types=['stairs','escalator','elevator']
const add=(o,k,x=1)=>o[k]=(o[k]??0)+x
const claims={fieldVerified:false,routeAuthorization:false,operationVerified:false}
export function summary({gates,vertical,bridges,outcomes},g){
  const z={cells:g.data.count,gates:gates.length,validGate:gates.filter(q=>q.valid).length}
  for(const kind of types)z[kind]=vertical.filter(t=>t.l.kind===kind).length
  z.vertical=vertical.length
  z.trials=outcomes.length
  z.accepted=bridges.length
  z.steps=0
  for(const r of outcomes)add(z,r.reason)
  for(const r of bridges){
    z.steps+=r.path.length-1
    add(z,(r.gate.l.from.paid?'exit':'enter')+(r.before?'Before':'After'))
    add(z,r.item.l.kind+'Pair')
  }
  z.gateTouched=gates.filter(q=>bridges.some(r=>r.gate===q)).length
  z.verticalTouched=vertical.filter(q=>bridges.some(r=>r.item===q)).length
  const entering=gates.filter(q=>!q.l.from.paid)
  const exiting=gates.filter(q=>q.l.from.paid)
  const sets=(key,accept)=>bridges.filter(r=>r.gate===key&&accept(r))
  for(const [name,which] of [['in',entering],['out',exiting]]){
    z[name+'Gate']=which.length
    for(const [mode,test] of [['Any',v=>true],['Lifts',v=>v.l.kind==='elevator'],['Foot',v=>v.l.kind!=='elevator']]){
      let paired=0
      for(const q of which){
        const a=sets(q,r=>r.before&&test(r.item)),b=sets(q,r=>!r.before&&test(r.item))
        if(a.length&&b.length)paired++
      }
      z[name+mode]=paired
    }
  }
  assert.equal(z.trials,z.gates*z.vertical*2)
  assert.equal(z.accepted,(z.straight??0)+(z.around??0))
  return z
}
export function merge(rows){
  const stats={},stations={}
  for(const [id,r] of Object.entries(rows)){
    assert.ok(id.startsWith('st-'))
    for(const k of ['all',r.source]){
      const a=stats[k]??={totals:{},withMetric:{}}
      add(a.totals,'stations')
      for(const [name,x] of Object.entries(r.z)){
        assert.ok(Number.isSafeInteger(x)&&x>=0,name)
        add(a.totals,name,x)
        if(x>0)add(a.withMetric,name)
      }
    }
    stations[id]=r
  }
  return {schema:1,...claims,stats,stations}
}
export function validate(report){
  const s=report.stats.all.totals
  const prev=parse('../maps/summary.json').pc
  assert.equal(s.stations,102)
  assert.equal(s.gates,prev.gate.eligible)
  for(const kind of types)assert.equal(s[kind],prev[kind].eligible)
  const ids=parse('../../station_system/stations.json')
  assert.deepEqual(Object.keys(report.stations).sort(),ids.filter(id=>!['st-0222','st-0205','st-0208'].includes(id)).sort())
  assert.deepEqual(merge(report.stations),report)
}
export async function collect(visit){
  const rows={}
  for await(const _row of extended(root,null,(app,g,r)=>{
    assert.equal(r.pinned,true);assert.equal(r.scene,true)
    const item=compile(app,g,r)
    rows[r.station]={source:r.source,z:summary(item,g)}
    visit?.(app,g,r,item)
    const n=Object.keys(rows).length
    if(n%20===0)console.log(n)
  })){}
  const report=merge(rows)
  validate(report)
  return report
}
export function save(name,data){
  const file=new URL(name,import.meta.url)
  if(existsSync(file))assert.deepEqual(parse(name),data)
  else writeFileSync(file,JSON.stringify(data,null,2)+'\n',{flag:'wx'})
}
if(process.argv.includes('--scan-platforms')){
  const report=await collect()
  save('summary.json',report)
  console.log(JSON.stringify(report.stats))
}
