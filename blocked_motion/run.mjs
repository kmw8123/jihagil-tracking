import assert from 'node:assert/strict'
import {fileURLToPath} from 'node:url'
import {writeFileSync,readFileSync} from 'node:fs'
import {MapDisplay,gap} from '../station_system/tracking.mjs'
import {source,hash,json} from '../station_system/source.mjs'
import {extended} from '../station_system/inventory.mjs'
import {exercise} from '../station_system/exercise.mjs'
import {decoder,original,scene,profile,inspect,clearance} from './mesh.mjs'
import {name,routeChecks} from './routes.mjs'
const here=p=>fileURLToPath(new URL(p,import.meta.url))
const coverage=json(here('baseline.json'))
const app=await source(process.argv[2])
const d=await decoder(app)
const readHash=p=>hash(readFileSync(p,'utf8').replaceAll('\r\n','\n'))
const files=['run.mjs','baseline.json','routes.mjs','mesh.mjs','../station_system/source.mjs',
  '../station_system/inventory.mjs','../station_system/exercise.mjs','../station_system/tracking.mjs',
  '../temporal_live/live.mjs','../temporal_input/stream.mjs','../temporal_vote/time.json']
const appFiles=['src/domain/physicalWalk.ts','src/data/line1SourceModels.json','src/data/line1Walk.ts',
  'src/data/yongsanBoarding.ts','public/draco/draco_wasm_wrapper.js','public/draco/draco_decoder.wasm']
const signatures=()=>({
  source:Object.fromEntries(files.map(f=>[f,readHash(here(f))])),
  app:Object.fromEntries(appFiles.map(f=>[f,f.endsWith('wasm')?hash(readFileSync(app.path(f))):readHash(app.path(f))]))})
const pins=signatures()
// Original and post-Onsu label engine. Retain the strict per-station
// comparison when replaying the historical probes on the updated engine.
const engines=['e23aa99ec3b43120d99f5968c7d85870d412a8cabc0670d3704a0992aa4cab17',
  'faf531cc60d742e7b4410d0a1b1d9e44c8ca64d2970c9b5cbac48c52e75e3656',
  // Paired-door cabin uses one axis for vertical motion. Routes are unchanged.
  'c0b88bfc50f1cb270b71f9ddd3bf967b780d843e373817d8a83d219fe5fba77f']
assert(engines.includes(pins.app['src/domain/physicalWalk.ts']))
const stations=[]
const failed=[]
// Observe the real replay, restoring the method before the positive control.
function observe(fn){
  const prev=MapDisplay.prototype.step
  const record=new WeakMap()
  MapDisplay.prototype.step=function(frame){
    if(!record.has(this))record.set(this,{origin:[...this.surface.point],distance:0})
    const state=record.get(this)
    if(this.index===1)state.axis=frame.delta.map(Math.sign)
    const result=prev.call(this,frame)
    state.distance=Math.max(state.distance,gap(state.origin,this.surface.point))
    if(this.index===25&&state.distance<=.1)failed.push(state)
    return result
  }
  return fn().finally(()=>{MapDisplay.prototype.step=prev})
}
function probe(map,i,axis,src,built){
  const [dx,dz]=axis,origin=map.xyz(i)
  const tx=map.cells[4*i]+dx,tz=map.cells[4*i+1]+dz
  let same=0,furniture=0,column=0
  for(let k=0;k<map.cells.length;k+=4){
    if(map.cells[k]!==tx||map.cells[k+1]!==tz)continue
    column++
    if(Math.abs(map.cells[k+2]-map.cells[4*i+2])<=285){
      same++;furniture+=Number(map.blockers.has(k/4))
    }
  }
  const step=map.step(i,dx,dz)
  const direct=map.walk({i,point:origin,paid:-1,arrived:false},dx,dz,.5)
  return {direction:name(axis),column,same,furniture,canStep:step>=0,
    directMm:Math.round(1000*gap(origin,direct.point)),
    envelope:clearance(src,axis,map.pitch),visible:clearance(built,axis,map.pitch),original:profile(src,axis,map.pitch),scene:profile(built,axis,map.pitch)}
}
try{
  const {StationNavigator}=await app.load('domain/physicalWalk')
  for(const st of app.locations){
    const ref=coverage.stations[st.id]
    if(!ref)continue
    failed.length=0
    const world=await extended(app,st)
    let {map}=world
    const routes=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding)
    const live=world.row.digest
    // Recreate the archived display as well as its frozen walk table.
    const scenePath=st.id==='st-0150'?app.path('artifacts/line1/dec25/seoul-original/scene.bin'):
      app.path('public/line1-physical',st.id,'scene.bin')
    if(live!==ref.digest){
      assert.equal(st.id,'st-0150')
      const spec=readFileSync(app.path('artifacts/line1/st-0150/walk.before.json'))
      const dir=app.path('public/line1-physical',st.id)
      const bytes=readFileSync(dir+'/surface.bin')
      const digest=hash([hash(spec),hash(readFileSync(scenePath)),hash(bytes)].join('/'))
      assert.equal(digest,ref.digest)
      map=new app.StationSurface(JSON.parse(spec),bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length))
      world.map=map
      world.agents=routes.map(r=>map.data.routes[r.id]?.start).filter(Boolean).map(q=>map.nearest(q)).filter(i=>i>=0)
    }
    const stats=await observe(()=>exercise(app,st,world))
    assert.deepEqual(stats,ref.replay)
    const unique=[...new Set(failed.map(t=>map.nearest(t.origin)))]
    const base=()=>unique.map(i=>({origin:map.xyz(i),floor:[],faces:[]}))
    const src=base(),built=base(),differences={}
    // The metro GLB is offset vertically in Seoul's composite atlas. These
    // frozen origins all belong to the metro model (not AREX/GTX).
    if(st.id==='st-0150'){
      const dy=map.data.atlas.metroVerticalOffset
      assert.equal(dy,18.4)
      for(const o of src)o.origin[1]-=dy
    }
    inspect(original(app,st.id,map.data.sha,d,differences),src)
    inspect(scene(readFileSync(scenePath)),built)
    const origins=[]
    for(const [pos,i] of unique.entries()){
      const labels=[...new Set(routes.filter(r=>map.data.routes[r.id]?.start&&map.nearest(map.data.routes[r.id].start)===i)
        .map(r=>r.boarding.startLabel??r.boarding.exit))]
      const axes=new Map(),attempts=[]
      for(const tr of failed.filter(t=>map.nearest(t.origin)===i)){
        const [a,b]=tr.axis,pair=[tr.axis,[-b,a]]
        for(const v of pair)axes.set(name(v),v)
        attempts.push({headings:pair.map(name),maxMm:Math.round(tr.distance*1000)})
      }
      const sides=Array.from(axes.values(),v=>probe(map,i,v,src[pos],built[pos]))
      const checks=routeChecks(app,map,StationNavigator,routes,i)
      const report={labels,floor:map.floor(i),attempts,sides,checks}
      console.log(st.label,labels,sides.map(u=>[u.direction,u.column,u.same,u.furniture]),checks)
      origins.push(report)
    }
    stations.push({station:st.label,id:st.id,digest:ref.digest,stats,differences,origins})
  }
  assert.deepEqual(signatures(),pins)
  const out={...pins,stations}
  assert.deepEqual(stations,json(here('audit.json')).stations,'Historical probe or route regression')
  if(process.argv.includes('--write'))writeFileSync(here('audit.json'),JSON.stringify(out,null,2)+'\n')
  else assert.deepEqual(out,json(here('audit.json')))
}finally{await app.close()}
