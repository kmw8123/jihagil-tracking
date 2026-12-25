// Preserve every excluded transition, including very short and oscillating labels.
// The previous 1,138 isolated samples and their results must remain unchanged.
import {source,layers,hash,json} from '../station_system/source.mjs'
import {local,version,label} from './windows.mjs'
import {gap} from '../station_system/tracking.mjs'
import {resolve} from 'node:path'
import {writeFileSync,mkdirSync,existsSync} from 'node:fs'
import assert from 'node:assert/strict'

const app=await source(process.argv[2])
const dir=resolve(local(app),'extra')
mkdirSync(dir,{recursive:true})
try{
  const {StationNavigator}=await app.load('domain/physicalWalk')
  const list=app.locations.filter(s=>s.key.startsWith('l1-')).map(st=>{
    const record=json(resolve(local(app),st.id+'.json'))
    return {st,record,count:record.stats.short+record.stats.nearby}
  }).filter(r=>r.count).sort((a,b)=>a.st.id.localeCompare(b.st.id))
  for(const {st,record,count} of list){
    const file=resolve(dir,st.id+'.json')
    const {map,digest}=layers(app,st)
    assert.equal(record.engine,version(app))
    assert.equal(record.digest,digest)
    if(existsSync(file)){
      assert.equal(json(file).original,hash(JSON.stringify(record)))
      continue
    }
    const routes=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding?.mode==='normal')
    const entries=new Map(),stats={short:0,nearby:0}
    let sourceEvents=0
    for(const r of routes){
      const nav=new StationNavigator(map,map.data.routes[r.id])
      const ids=nav.routeFrom(nav.begin,30000)
      const levels=ids.map(i=>label(app,map,i))
      const stride=Math.max(1,Math.round(.60/map.pitch))
      const poses=[nav.begin]
      for(const id of ids.slice(1)){
        const p=map.xyz(id),w=poses.at(-1)
        const next=map.walk(w,p[0]-w.point[0],p[2]-w.point[2],gap(w.point,p))
        assert.equal(next.i,id)
        poses.push(next)
      }
      for(let i=1;i<ids.length;i++){
        if(levels[i]===levels[i-1])continue
        const low=Math.max(0,i-stride*8),high=Math.min(ids.length-1,i+stride*10)
        const t=Math.ceil((i-low)/stride),after=Math.ceil((high-i)/stride)
        const reason=t<6||after<6?'short':
          (levels.slice(low,i).some(f=>f!==levels[i-1])||levels.slice(i,high+1).some(f=>f!==levels[i]))?'nearby':null
        if(!reason)continue
        stats[reason]++
        const times=[low]
        for(let j=1-t;j<after;j++)times.push(i+j*stride)
        times.push(high)
        assert.equal(times[t],i)
        const transitions=[]
        for(let j=low+1;j<=high;j++)if(levels[j-1]!==levels[j])
          transitions.push({at:j-i,from:levels[j-1],to:levels[j],rise:Math.round(1000*(poses[j].point[1]-poses[j-1].point[1]))})
        const a=poses[low],b=poses[high]
        const q={reason,t,transitions,start:a.i,bank:a.paid,transferred:!!a.transferred,
          endBank:b.paid,endTransfer:!!b.transferred,ids:times.map(k=>ids[k])}
        entries.set(JSON.stringify(q),q)
        sourceEvents++
      }
    }
    assert.equal(sourceEvents,count)
    for(const [k,v] of Object.entries(stats))assert.equal(v,record.stats[k])
    writeFileSync(file,JSON.stringify({id:st.id,original:hash(JSON.stringify(record)),stats,windows:[...entries.values()]}),{flag:'wx'})
    console.log(st.id,count,entries.size)
  }
}finally{await app.close()}
