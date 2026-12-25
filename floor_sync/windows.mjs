// The application's walking route is used only by this synthetic test generator.
// The tracker consumes clocked x,z,delta,level. It does not receive navigation.
import {levelCode,gap} from '../station_system/tracking.mjs'
import {layers,source,hash} from '../station_system/source.mjs'
import {readFileSync,writeFileSync,existsSync,mkdirSync} from 'node:fs'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'

export const local=app=>resolve(app.root,'artifacts/line1/dec25/floor-clock-02')
export const label=(app,map,id)=>{
  const [,y,z]=map.xyz(id)
  return levelCode(app.stationFloorLabel(map.data.station,map.floor(id),y,z))
}
export const version=app=>hash(readFileSync(app.path('src/domain/physicalWalk.ts'),'utf8').replaceAll('\r\n','\n'))

function segments(app,map,nav,dist){
  const ids=nav.routeFrom(nav.begin,30000)
  assert(ids.length>1&&ids.length<30000&&!nav.stepFree)
  let w=nav.begin
  const states=[w]
  for(let k=1;k<ids.length;k++){
    const p=map.xyz(ids[k])
    const len=gap(w.point,p)
    assert(len<=map.pitch*1.01)
    w=map.walk(w,p[0]-w.point[0],p[2]-w.point[2],len)
    assert(w.i===ids[k])
    states.push(w)
  }
  const levels=ids.map(i=>label(app,map,i))
  const events=[]
  const stride=Math.max(1,Math.round(dist/map.pitch))
  for(let i=1;i<ids.length;i++){
    if(levels[i]===levels[i-1])continue
    if(!Number.isFinite(levels[i-1])||!Number.isFinite(levels[i])){
      events.push({status:'unlabelled'});continue
    }
    // Fix simulation phase. First target-floor sample is the actual crossing.
    const low=Math.max(0,i-stride*8)
    const high=Math.min(ids.length-1,i+stride*10)
    const path=[]
    for(let k=i;k>low;k-=stride)path.unshift(k)
    path.unshift(low)
    for(let k=i+stride;k<high;k+=stride)path.push(k)
    if(high!==i)path.push(high)
    const t=path.indexOf(i)
    if(t<6||path.length-t<7){events.push({status:'short'});continue}
    if(levels.slice(low,i).some(f=>f!==levels[i-1])||
       levels.slice(i,high+1).some(f=>f!==levels[i])){
      events.push({status:'nearby'});continue
    }
    const a=states[low],b=states[high]
    events.push({status:'test',start:a.i,bank:a.paid,transferred:!!a.transferred,
      endBank:b.paid,endTransfer:!!b.transferred,t,ids:path.map(k=>ids[k])})
  }
  return events
}

export async function extract(app,st,Nav){
  const {map,digest}=layers(app,st)
  const routes=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding?.mode==='normal')
  const windows=new Map()
  const stats={normal:routes.length,errors:0,none:0,short:0,nearby:0,unlabelled:0,test:0}
  const failed=[]
  for(const route of routes){
    try{
      const nav=new Nav(map,map.data.routes[route.id])
      const seq=segments(app,map,nav,.60)
      if(!seq.length)stats.none++
      for(const row of seq){
        stats[row.status]++
        if(row.status==='test')windows.set(JSON.stringify(row),row)
      }
    }catch(e){
      stats.errors++
      failed.push([route.id,e.message.slice(0,120)])
    }
  }
  return {id:st.id,digest,engine:version(app),stats,failed,windows:[...windows.values()]}
}
export async function make(folder){
  const app=await source(folder)
  const dir=local(app)
  mkdirSync(dir,{recursive:true})
  try{
    const {StationNavigator}=await app.load('domain/physicalWalk')
    for(const st of app.locations.filter(s=>s.key.startsWith('l1-'))){
      const file=resolve(dir,st.id+'.json')
      if(existsSync(file)){
        const old=JSON.parse(readFileSync(file,'utf8'))
        assert(old.engine===version(app)&&old.digest===layers(app,st).digest)
        continue
      }
      const entry=await extract(app,st,StationNavigator)
      writeFileSync(file,JSON.stringify(entry),{flag:'wx'})
      console.log(st.id,entry.stats.normal,entry.stats.errors,entry.windows.length,entry.failed[0]??'')
    }
  }finally{await app.close()}
}
