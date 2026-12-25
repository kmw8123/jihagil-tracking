import assert from 'node:assert/strict'
import {isDeepStrictEqual} from 'node:util'
import {readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {source,hash,json} from '../station_system/source.mjs'
import {extended} from '../station_system/inventory.mjs'
import {exercise} from '../station_system/exercise.mjs'
import {inspect,profile,scene,clearance} from './mesh.mjs'
import {traverse} from './routes.mjs'
const here=p=>fileURLToPath(new URL(p,import.meta.url))
const app=await source(process.argv[2])
try{
  const st=app.locations.find(s=>s.id==='st-0150')
  const {StationNavigator}=await app.load('domain/physicalWalk')
  const world=await extended(app,st)
  const {map}=world
  const prior=app.read('artifacts/line1/st-0150/walk.before.json')
  const before=json(here('baseline.json')).stations[st.id]
  for(const [k,v] of Object.entries(prior.routes))assert(isDeepStrictEqual(map.data.routes[k],v),'Retained route definition has changed')
  const added=Object.entries(map.data.routes).filter(([k])=>!prior.routes[k])
  assert.equal(added.length,3)
  const stats=await exercise(app,st,world)
  const audit=added.map(([k,q])=>{
    const nav=new StationNavigator(map,q)
    return traverse(nav,nav.routeFrom(nav.begin,30000))
  })
  const walks=Object.values(map.data.routes).filter(r=>r.number==='C1')
  assert.equal(walks.length,4)
  assert(walks.every(q=>isDeepStrictEqual(q.start,walks[0].start)))
  const origin={origin:walks[0].start,floor:[],faces:[]}
  const buffer=readFileSync(app.path('public/line1-physical',st.id,'scene.bin'))
  inspect(scene(buffer),[origin])
  const axis=[1,0]
  const restored={...profile(origin,axis,map.pitch),body:clearance(origin,axis,map.pitch)}
  const archive=json(here('audit.json')).stations.find(r=>r.id===st.id)
  const reference=archive.origins.find(r=>r.labels.includes('1번 출구 연결 통로')).sides.find(r=>r.direction==='+X')
  assert.deepEqual(restored,{...reference.original,body:reference.envelope})
  assert(reference.scene.near.every(v=>!v)&&restored.near.every(Boolean))
  const sourceFiles=['seoul.mjs','mesh.mjs','audit.json','routes.mjs','baseline.json','../station_system/exercise.mjs',
      '../station_system/source.mjs','../station_system/inventory.mjs','../station_system/tracking.mjs']
  const result={source:Object.fromEntries(sourceFiles.map(f=>[f,hash(readFileSync(here(f),'utf8').replaceAll('\r\n','\n'))])),
    station:st.label,prior:before.digest,current:world.row.digest,kept:Object.keys(prior.routes).length,
    extra:added.length,audit,stats,restored}
  console.log(st.label,stats,audit)
  if(process.argv.includes('--write'))writeFileSync(here('seoul.json'),JSON.stringify(result,null,2)+'\n')
  else assert.deepEqual(result,json(here('seoul.json')))
}finally{await app.close()}
