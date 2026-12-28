// Independent route continuation. Frozen estimators only; no threshold fitting.
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {withStairs} from '../approach_graph/measure.mjs'
import {parallel} from '../approach_graph/offset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {make} from '../pressure_gap/model.mjs'
import {leave} from '../pressure_gap/exit.mjs'
import {score,sum,joint} from '../pressure_gap/score.mjs'

const read=k=>readFileSync(new URL(k,import.meta.url))
const hash=k=>createHash('sha256').update(read(k)).digest('hex')
function pins(){
  const first=JSON.parse(read('../pressure_gap/summary.json'))
  const next=JSON.parse(read('../pressure_gap/followup.json'))
  for(const a of [first,next])for(const [k,v] of Object.entries(a.source))
    assert.equal(hash('../pressure_gap/'+k),v)
  return Object.fromEntries(['run.mjs','../pressure_gap/summary.json','../pressure_gap/followup.json']
    .map(k=>[k,hash(k)]))
}
function snap(m,input,create){
  return Object.assign(create(input),m,{beam:m.beam.map(p=>({...p,queue:[...p.queue]})),h:m.h.slice()})
}
export function status(truth,path,j,alive){
  if(!alive)return 'lost'
  let i=j-1
  while(i>=0&&!truth[i])i--
  return i>=0&&joint(path[i],truth[i])?'tracked':'uncertain'
}
function evaluate(r,obs,out,n){
  const {graph,origin}=r
  const input={graph,origin,prior}
  const ref=make(input),bc=withStairs(input)
  const targets=r.events.filter(e=>e.kind==='elevator')
  assert.ok(targets.length>0)
  const pre=new Map(),path=[]
  for(const [i,x] of obs.entries()){
    if(targets.some(e=>e.sample===i))pre.set(i,snap(ref,input,make))
    const pred=ref.step(x)
    assert.deepEqual(bc.step(x),pred)
    path.push(pred)
  }
  return targets.map((target,k)=>{
    const j=target.sample,base=pre.get(j),end=j+n
    assert.ok(base&&end<=obs.length)
    const group=status(r.truth,path,j,base.beam.length)
    const trial={j,n,target}
    const clean=score(r,path,{j,n:0,target})
    const row={runs:1,clean5:clean.target5,cleanPosition:clean.landing_two,
      active:+base.beam.some(p=>p.lift?.e.link.directionId===target.link.directionId)}
    for(const [name,makeArm] of [['gap',make],['exit',leave]]){
      const state=snap(base,input,makeArm)
      const p=path.slice(0,j)
      for(let i=j;i<obs.length;i++){
        const s=i<end?{...obs[i],pressure:null}:obs[i]
        const q=state.step(s)
        if(i<end)assert.ok(q.pending&&!q.event)
        p.push(q)
      }
      const q=score(r,p,trial)
      for(const k of ['ticks','hit3','hit5','end5','unlabeled','afterHit','afterTicks','afterWrongFloor','falseRide','falseGate',
                       'early','target5','resume_two','landing_two','gapHit','gapClaim'])row[name+'_'+k]=q[k]
      row[name+'_lost']=+!state.beam.length
      if(group==='lost')assert.equal(q.afterHit+q.target5,0)
      if(k===0){
        const test=makeArm(input)
        for(let i=0;i<end;i++){
          const s=i<j?obs[i]:{...obs[i],pressure:null}
          assert.deepEqual(test.step(s),p[i])
        }
        out.prefixes++
      }
    }
    row.gain=+(!row.gap_target5&&row.exit_target5)
    row.loss=+(row.gap_target5&&!row.exit_target5)
    return {group,row,which:k?'later':'first'}
  })
}
export async function replay(n,log=()=>{}){
  assert.ok(n===4||n===1)
  const out={source:pins(),synthetic:true,fieldVerified:false,n,prefixes:0,stations:{},tables:{},pairs:{}}
  const seen={}
  const summary=await visitCore(r=>{
    const {map,observations,origin}=r
    const unique=seen[map.key]??=new Set()
    const key=JSON.stringify([origin,observations])
    if(unique.has(key))return
    const seq=unique.size
    unique.add(key)
    if(seq<8||seq>=16)return
    const seed=83001+(map.key==='wangsimni'?1000:0)+seq*2
    const count=r.events.filter(e=>e.kind==='elevator').length
    const s=out.stations[map.key]??={}
    sum(s,{routes:1,lifts:count})
    let middle
    for(const [which,sign] of [['center',0],['left',1],['right',-1]]){
      const sample=sign?parallel(r,sign):r
      if(sign){
        sum(s,{[which+'HeldBlocks']:sample.held,[which+'AcceptedBlocks']:sample.blocks,
          [which+'Changed']: +(sample.changed>0),[which+'UnchangedLifts']: !sample.changed?count:0})
      }
      const a=evaluate(sample,perturb(sample.observations,seed),out,n)
      if(!sign)middle=a
      for(const [i,{row,group,which:order}] of a.entries()){
        const by=out.tables[which]??={}
        for(const tag of ['all',map.key,order,group,order+'_'+group,group==='lost'?'lostBefore':'alive']){
          sum(by[tag]??={},row)
        }
        if(sign){
          const base=middle[i].row
          const both=group==='tracked'&&middle[i].group==='tracked'
          const valid=sample.changed>0
          const tags=['all',...(valid?['changed']:[]),...(both&&valid?['trackedBoth']:[])]
          for(const tag of tags){
            const metric=out.pairs[which]??={}
            sum(metric[tag]??={},{events:1,center:base.exit_target5,side:row.exit_target5,
              gain:+(!base.exit_target5&&!!row.exit_target5),loss:+(base.exit_target5&&!row.exit_target5)})
          }
        }
      }
    }
    log(map.key,seq,count)
  },{limit:20,compileStation:fullMap,allow:(k,m)=>k!=='gangnam'&&m==='elevator'})
  for(const k of ['ddp','wangsimni']){
    const {attempts,walks,held}=summary[k].elevator
    out.stations[k]={...out.stations[k],attempts,walks,held,unique:seen[k]?.size??0}
  }
  assert.deepEqual(pins(),out.source)
  return out
}
if(process.argv.includes('--four')||process.argv.includes('--one')){
  const n=process.argv.includes('--four')?4:1
  const out=await replay(n,console.log)
  const url=new URL('result'+n+'.json',import.meta.url)
  const text=JSON.stringify(out,null,2)+'\n'
  assert.ok(Buffer.byteLength(text)<200000)
  if(existsSync(url))assert.deepEqual(out,JSON.parse(readFileSync(url)))
  else writeFileSync(url,text,{flag:'wx'})
  console.log(out.stations)
}
