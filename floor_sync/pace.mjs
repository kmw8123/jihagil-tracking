import {source,hash,layers,json} from '../station_system/source.mjs'
import {cellSurface,gap} from '../station_system/tracking.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {label,version,local} from './windows.mjs'
import {WalkingSync} from './walking.mjs'
import {RestartSync} from './pause.mjs'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
const file=p=>fileURLToPath(new URL(p,import.meta.url))
const report=json(file('isolated.json'))
const model=new TimeModel(json(file('../temporal_vote/time.json')))
const inputs=[...Object.keys(report.inputs),'pace.mjs','pause.mjs','isolated.json','PACE.md']
const stamps=()=>Object.fromEntries(inputs.map(p=>[p,hash(readFileSync(file(p),'utf8').replaceAll('\r\n','\n'))]))
const sum=(a,b)=>{for(const [k,v] of Object.entries(b))a[k]=(a[k]??0)+v;return a}

function rebuild(app,m,q){
  let w={i:q.start,point:m.xyz(q.start),paid:q.bank,transferred:q.transferred,arrived:false}
  const ids=[w.i]
  for(const goal of q.ids.slice(1)){
    const end=m.xyz(goal)
    const part=(p,n)=>{
      if(p.i===goal)return []
      if(n===0||Math.abs(end[0]-p.point[0])+Math.abs(end[2]-p.point[2])>n*m.pitch+.001)return null
      for(const [x,z] of [[1,0],[-1,0],[0,1],[0,-1]]){
        const k=m.step(p.i,x,z)
        if(k<0)continue
        const a=m.walk(p,x,z,m.pitch)
        if(a.i!==k)continue
        const tail=part(a,n-1)
        if(tail)return [a,...tail]
      }
      return null
    }
    let path=null
    for(let n=0;n<=4&&!path;n++)path=part(w,n)
    if(!path)return null
    for(const k of path){w=k;ids.push(w.i)}
  }
  const f=ids.map(i=>label(app,m,i))
  if(f.filter((u,j)=>j&&u!==f[j-1]).length!==1||w.paid!==q.endBank||!!w.transferred!==q.endTransfer)return null
  return ids
}

function trial(app,m,q,ids,hold,Type){
  const s=cellSurface(app,m,q.start,q.bank,q.transferred)
  const tracker=new Type(model,s,0,app,m)
  const stats={n:1,ticks:ids.length,resume:0,pending:0,wrong:0,pass3:0,pass5:0}
  let got
  for(let j=0;j<ids.length;j++){
    const p=m.xyz(ids[j])
    const [x,,z]=p,[x0,,z0]=m.xyz(ids[j?j-1:0])
    const level=label(app,m,ids[j])
    const signal=hold&&j>=q.t?label(app,m,ids.at(-1)):level
    const ms=500*j,before=s.point
    got=tracker.step({station:m.data.station,ms,sensorMs:ms,base:[x,z,signal],reference:signal,
      delta:[x-x0,z-z0],grid:j%2?null:{tick:j,candidates:[]}})
    assert(gap(before,s.point)<=1.50001)
    if(hold&&j>=q.t&&j<q.t+12)assert(gap(s.point,before)<.0001&&!got.approach)
    if(got.status!=='mapped')stats.pending++
    else if(!s.accepts(level))stats.wrong++
    else{
      if(gap(s.point,p)<=3)stats.pass3++
      if(gap(s.point,p)<=5)stats.pass5++
    }
  }
  stats.resume=Number(got.status==='mapped'&&s.accepts(label(app,m,ids.at(-1)))&&
    s.bank===q.endBank&&s.transferred===q.endTransfer&&gap(s.point,m.xyz(ids.at(-1)))<=1)
  return stats
}
const app=await source(process.argv[2])
const output={inputs:stamps(),engine:version(app),rebuildFailed:0,cases:{},stations:[]}
try{
  assert.equal(output.engine,report.engine)
  for(const k of Object.keys(report.inputs))assert.equal(output.inputs[k],report.inputs[k])
  for(const ref of report.stations){
    const st=app.locations.find(s=>s.id===ref.id)
    const base=json(resolve(local(app),st.id+'.json'))
    assert.equal(ref.source,hash(JSON.stringify(base)))
    const {map,digest}=layers(app,st)
    assert.equal(map.pitch,.15)
    assert.equal(digest,base.digest)
    const counts={}
    for(const q of base.windows){
      const dense=rebuild(app,map,q)
      if(!dense)output.rebuildFailed++
      for(const stride of [2,3,5,6,8]){
        const ids=dense?.filter((_,i)=>i%stride===0||i===dense.length-1)
        const row=ids?trial(app,map,q,ids,false,RestartSync):{n:1,resume:0,ticks:1,pending:1}
        sum(output.cases['stride'+stride]??={},row)
        counts['stride'+stride]=(counts['stride'+stride]??0)+row.resume
      }
      const ids=q.ids.slice()
      ids.splice(q.t,0,...Array(12).fill(ids[q.t-1]))
      for(const [name,kind] of [['before',WalkingSync],['restart',RestartSync]]){
        const row=trial(app,map,q,ids,true,kind)
        sum(output.cases[name]??={},row)
        counts[name]=(counts[name]??0)+row.resume
      }
    }
    output.stations.push({id:st.id,n:base.windows.length,counts})
    if(output.stations.length%20===0)console.log(output.stations.length)
  }
  assert.deepEqual(output.inputs,stamps())
  console.log('Unavailable',output.rebuildFailed)
  console.table(output.cases)
  const target=file('pace.json')
  if(process.argv.includes('--write')&&!existsSync(target))writeFileSync(target,JSON.stringify(output,null,2)+'\n',{flag:'wx'})
  else assert.deepEqual(output,json(target))
}finally{await app.close()}
