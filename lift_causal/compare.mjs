// Local verification pipe. No network, files with sensor values or label fields.
import {readFileSync} from 'node:fs'
import {createInterface} from 'node:readline'
import {readForest,Inertial} from './inertial.mjs'
import {Fusion,loadLift} from './portable.mjs'
import assert from 'node:assert/strict'

const meta=JSON.parse(readFileSync(new URL('./resources.json',import.meta.url)))
const data=readFileSync(process.argv[2]),pressure=readFileSync(process.argv[3])
const forest=await readForest(data,meta.inertial.sha256)
const runtime=await loadLift(data,pressure)
function unpack(encoded,n){
  const b=Buffer.from(encoded,'base64'),out=[]
  assert(b.length%(8*n)===0)
  for(let i=0;i<b.length;i+=8*n){
    const row=[]
    for(let j=0;j<n;j++)row.push(b.readDoubleLE(i+j*8))
    out.push(row)
  }
  return out
}
function replay(p,events,end,mode){
  const groups=new Map(),delta=mode==='delayed'?2:0
  if(mode!=='missing'){
    for(const [t,v,d] of p){
      if(t+delta>end)break
      if(v||d)groups.set(t+delta,[[v,d],[]])
    }
  }
  for(const [t,e] of events){
    if(t>end)break
    if(!groups.has(t))groups.set(t,[null,[]])
    groups.get(t)[1].push(e)
  }
  if(!groups.has(end))groups.set(end,[null,[]])
  const engine=new Fusion(),out={pressure:[],immediate:[],wait:[]}
  for(const t of Array.from(groups.keys()).sort((a,b)=>a-b)){
    const v=engine.update(t,...groups.get(t))
    for(const k in out)out[k].push(...v[k])
  }
  return out
}
function summarize(row){
  const m=new Inertial(forest),pairs=[],alarms=[]
  const p=unpack(row.clock,3)
  for(const [time,...values] of unpack(row.bin,5)){
    const b=values.some(Number.isNaN)?null:values
    const e=m.update(b)
    if(!e)continue
    pairs.push([e.tick,e.direction,e.score,Number(e.alarm)])
    if(e.alarm)alarms.push([time,e])
  }
  const results={}
  for(const mode of ['observed','delayed','missing'])results[mode]=replay(p,alarms,p.at(-1)[0],mode)
  return {pairs,results}
}
function raw(row){
  const readings={acc:unpack(row.a,4),gyro:unpack(row.g,4),pressure:unpack(row.p,2)}
  const first=Math.min(...Object.values(readings).map(v=>v[0]?.[0]??Infinity))
  const last=Math.max(...Object.values(readings).map(v=>v.at(-1)?.[0]??0))
  const app=runtime.newSession(),out=[],positions={acc:0,gyro:0,pressure:0}
  for(let j=Math.ceil(first*2);j<=Math.ceil(last*2);j++){
    const msg={}
    for(const [k,v] of Object.entries(readings)){
      const old=positions[k]
      while(positions[k]<v.length && v[positions[k]][0]<=j*.5)positions[k]++
      msg[k]=v.slice(old,positions[k])
    }
    for(const e of app.update(j*500,msg)){
      assert(e.deliveredMs===j*500 && e.decisionTime<=j*.5 && e.decisionTime>=j*.5-.5)
      out.push([e.decisionTime-first,e.direction])
    }
  }
  return {out,bins:app.inertial.index+1}
}
for await(const line of createInterface({input:process.stdin})){
  const row=JSON.parse(line)
  console.log(JSON.stringify(row.a===undefined?summarize(row):raw(row)))
}
