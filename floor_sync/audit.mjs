// Second independent replay and audit of the excluded short/clustered events.
import {source,hash,layers,json} from '../station_system/source.mjs'
import {MapDisplay,cellSurface,gap} from '../station_system/tracking.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {label,version,local} from './windows.mjs'
import {WalkingSync} from './walking.mjs'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'

const file=p=>fileURLToPath(new URL(p,import.meta.url))
const previous=json(file('report.json'))
const model=new TimeModel(json(file('../temporal_vote/time.json')))
const inputs=[...Object.keys(previous.inputs),'extra.mjs','walking.mjs','audit.mjs','report.json',
 '../lift_map/adapter.mjs','../lift_link/bridge.mjs','../lift_map/aligned.mjs']
const signatures=()=>Object.fromEntries(inputs.map(p=>[p,hash(readFileSync(file(p),'utf8').replaceAll('\r\n','\n'))]))
const scenarios={onTime:0,early1:2,early2:4,late2:-4,wrong:99,gap:4}
const sum=(a,b)=>{for(const [k,v] of Object.entries(b))a[k]=(a[k]??0)+v;return a}

function run(app,map,q,name){
  const lead=scenarios[name]
  const initial=()=>cellSurface(app,map,q.start,q.bank,q.transferred)
  const old=new MapDisplay(model,initial(),0)
  const trial=new WalkingSync(model,initial(),0,app,map)
  const f=q.ids.map(i=>label(app,map,i)),p=q.ids.map(i=>map.xyz(i))
  const r={n:1,ticks:p.length,old:0,trial:0,assists:0,fixed:0,lost:0,oldWrong:0,wrong:0,
    oldPending:0,pending:0,old3:0,trial3:0,old5:0,trial5:0,bank:0,floor:0,space:0}
  const state=[]
  for(let j=0;j<p.length;j++){
    const [x,,z]=p[j]
    const [a,,b]=p[j?j-1:0]
    const seen=name==='wrong'?(j>=q.t-4&&j<q.t?99:f[j]):f[Math.min(f.length-1,Math.max(0,j+lead))]
    const missing=name==='gap'&&j>=q.t-2&&j<q.t
    const ms=j*500
    const obs={station:map.data.station,ms,sensorMs:missing?null:ms,reference:seen,base:[x,z,seen],
      delta:[x-a,z-b],grid:j%2?null:{tick:j,candidates:[]}}
    for(const [k,t] of [old,trial].entries()){
      const s=t.surface
      const before=s.point
      const got=t.step(obs)
      assert(gap(before,s.point)<=1.50001&&!got.fieldVerified)
      if(missing||seen===99)assert(!got.approach&&got.status!=='mapped')
      if(got.approach)r.assists++
      const valid=got.status==='mapped'
      if(!valid)r[k?'pending':'oldPending']++
      else if(!s.accepts(f[j]))r[k?'wrong':'oldWrong']++
      else {
        if(gap(s.point,p[j])<=3)r[k?'trial3':'old3']++
        if(gap(s.point,p[j])<=5)r[k?'trial5':'old5']++
      }
      state[k]=valid
    }
  }
  for(const [k,t] of [old,trial].entries()){
    const s=t.surface
    const bank=s.bank===q.endBank&&s.transferred===q.endTransfer
    const floor=s.accepts(f.at(-1))
    const near=gap(s.point,p.at(-1))<=1.
    r[k?'trial':'old']=Number(state[k]&&bank&&floor&&near)
    if(k){r.bank=Number(!bank);r.floor=Number(!floor);r.space=Number(!near)}
  }
  r.fixed=Number(r.trial>r.old)
  r.lost=Number(r.trial<r.old)
  return r
}
const extra=process.argv.includes('--extra')
const app=await source(process.argv[2])
const rows=app.locations.filter(s=>s.key.startsWith('l1-'))
const out={extra,inputs:signatures(),engine:version(app),counts:{},cases:{},kinds:{},stations:[]}
const path=file(extra?'additional.json':'isolated.json')
try{
  assert.equal(previous.engine,out.engine)
  for(const key of Object.keys(previous.inputs))assert.equal(out.inputs[key],previous.inputs[key])
  for(const st of rows){
    const base=json(resolve(local(app),st.id+'.json'))
    const ref=previous.stations.find(r=>r.id===st.id)
    assert.equal(ref.source,hash(JSON.stringify(base)))
    if(extra&&!(base.stats.nearby+base.stats.short))continue
    const q=extra?json(resolve(local(app),'extra',st.id+'.json')):base
    if(extra)assert.equal(q.original,ref.source)
    if(!q.windows.length)continue
    const {map,digest}=layers(app,st)
    assert(q.id===st.id&&base.digest===digest)
    const record={id:st.id,count:q.windows.length,source:hash(JSON.stringify(q)),cases:{}}
    if(extra)assert.equal(q.stats.short+q.stats.nearby,base.stats.short+base.stats.nearby)
    for(const example of q.windows){
      const kind=example.reason??'isolated'
      const group=out.kinds[kind]??={}
      const f=example.ids.map(i=>label(app,map,i))
      const nchanges=f.slice(1).filter((v,k)=>v!==f[k]).length
      sum(out.counts,{total:1,noVisibleChange:Number(!nchanges),multiple:Number(nchanges>1),
        endsOnStartLevel:Number(f[0]===f.at(-1)),collapsed:Number(nchanges<(example.transitions?.length??1))})
      for(const scenario of Object.keys(scenarios)){
        const r=run(app,map,example,scenario)
        sum(group[scenario]??={},r)
        sum(out.cases[scenario]??={},r)
        sum(record.cases[scenario]??={},r)
      }
    }
    if(!extra)for(const [k,v] of Object.entries(record.cases)){
      assert.equal(v.old,ref.cases[k].old)
      assert.equal(v.oldWrong,ref.cases[k].badOld)
      assert.equal(v.oldPending,ref.cases[k].missOld)
    }
    // Persist station counts, not sensor positions, timestamps or route geometry.
    for(const k of Object.keys(record.cases)){
      const v=record.cases[k]
      record.cases[k]=[v.old,v.trial,v.fixed,v.lost,v.wrong,v.pending]
    }
    out.stations.push(record)
    if(out.stations.length%20===0)console.log('Stations',out.stations.length)
  }
  assert.deepEqual(out.inputs,signatures())
  console.log(out.counts,out.stations.length)
  for(const [k,v] of Object.entries(out.cases))console.log(k,v.old,v.trial,v.lost,v.wrong,v.trial5,v.ticks)
  if(process.argv.includes('--write')&&!existsSync(path))writeFileSync(path,JSON.stringify(out,null,2)+'\n',{flag:'wx'})
  else assert.deepEqual(out,json(path))
}finally{await app.close()}
