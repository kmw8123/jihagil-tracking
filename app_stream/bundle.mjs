// Compile the existing WebView app with an in-memory, research-only overlay.
// Never write to the application's working tree, public, dist or release.
import {createHash} from 'node:crypto'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {resolve,join,relative,sep} from 'node:path'
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {verifyGangnam} from '../link_evidence/verify.mjs'
const path=k=>fileURLToPath(new URL(k,import.meta.url))
const root=resolve(process.argv[2])
const evidence=await verifyGangnam(root)
assert.deepEqual(evidence,JSON.parse(readFileSync(path('../link_evidence/evidence.json'),'utf8')))
const pace=readFileSync(process.argv[3])
const time=readFileSync(path('../temporal_vote/time.json'),'utf8')
const sha=bytes=>createHash('sha256').update(bytes).digest('hex')
const walking=readFileSync(join(process.env.JIHAGIL_DATA,'vertical_modes','landing-walk-4s-v1.json'))
assert.equal(sha(walking),JSON.parse(readFileSync(path('../landing_session/walk-lock.json'),'utf8')).training.model)
const resources=JSON.parse(readFileSync(path('../lift_causal/resources.json'),'utf8'))
const weights=['inertial','pressure'].map(k=>{
  const {name,sha256}=resources[k]
  const b=readFileSync(join(process.env.JIHAGIL_DATA,'vertical_modes',name))
  assert.equal(sha(b),sha256)
  return k+'Bytes='+JSON.stringify(b.toString('base64'))
}).join(',')
assert.equal(sha(pace),JSON.parse(readFileSync(path('../pace_transfer/portable.json'),'utf8')).digest)
const {build}=await import(pathToFileURL(join(root,'node_modules/vite/dist/node/index.js')))
const files={}
const gang=`
    const independent=researchMovement.current
    const point=[r.truth.x,r.truth.y,r.truth.z],floor=r.truth.floor,zone=r.fareZone
    const compare=gangnamConfig({point,floor,paid:zone},independent,map,catalog,gangnamSurface,zoneAt)
    bindDoors(compare,map)
`
const interchange=`
    const initial={...active.pose,p:[...active.pose.p]}
    const compare=interchangeConfig(code,initial,engine,interchangeSurface)
`
const imports="import {gangnamConfig,interchangeConfig} from 'virtual:jihagil-landing';import {gangnamMetadata} from 'virtual:jihagil-links';import {stationFareZoneAt as zoneAt} from '/src/domain/stationFareZones';import {prepareDoors,bindDoors} from 'virtual:jihagil-doors';\n"
const overlay={
 'services/prototypeGpsSource.ts':[
  ['onStatus?:(message:string)=>void','onStatus?:(message:string)=>void,openComparison?:(token:number)=>void|(()=>void)'],
  ['stopNative=()=>{window.removeEventListener','const disconnect=openComparison?.(token);stopNative=()=>{disconnect?.();window.removeEventListener']],
 'services/gpsSession.ts':[
  ['import tracks',"import {attach} from 'virtual:jihagil-preview';\nimport tracks"],
  ['lift:boolean,notify:(text:string)=>void){','lift:boolean,notify:(text:string)=>void,compare?:unknown){'],
  ['startPrototypeGps(accept,report);','startPrototypeGps(accept,report,token=>attach(token,compare));']],
 'Interchange.tsx':[
  ['const session=env?openGps',interchange+'const session=env?openGps'],
  ['start,active.avoidSteps,setSignal):null','start,active.avoidSteps,setSignal,compare):null']],
 'PositionLab.tsx':[
  ['.then(([base,navigator,','.then(async ([base,navigator,'],
  ['navigatorRef.current=navigator;','await prepareDoors(m,scene,zoneAt);if(!live)return;navigatorRef.current=navigator;'],
  ['.then(parsePositionLabMap)','.then(raw=>gangnamMetadata(parsePositionLabMap(raw),raw))'],
  ['const surfaceMovement=useRef','const researchMovement=useRef<null|(()=>SurfaceMovement)>(null);const surfaceMovement=useRef'],
  ['surfaceMovement.current=withStationFloorClearance(movement(),scene,m.connectors);',
   'researchMovement.current=()=>withStationFloorClearance(movement(),scene,m.connectors);surfaceMovement.current=researchMovement.current();'],
  ['const env=gangnamSurface(m,map,catalog,r.fareZone);',gang+'const env=gangnamSurface(m,map,catalog,r.fareZone);'],
  ['startId,preferElevator,setSignal);','startId,preferElevator,setSignal,compare);']]
}
const plugin={
 name:'isolated-walk-comparison',enforce:'pre',
 resolveId(id){
   if(id==='virtual:jihagil-doors')return path('anchors.mjs')
   if(id==='virtual:jihagil-evidence')return '\0jihagil-evidence'
   if(id==='virtual:jihagil-landing')return path('../landing_session/config.mjs')
   if(id==='virtual:jihagil-links')return path('../mobile_links/links.mjs')
   if(id==='virtual:jihagil-preview')return path('preview.mjs')
   if(id==='virtual:jihagil-geo')return join(root,'src/domain/stationGeo.ts')
   if(id==='virtual:jihagil-weights')return '\0jihagil-weights'
 },
 load(id){
   if(id==='\0jihagil-evidence')return 'export default '+JSON.stringify(evidence)
   if(id==='\0jihagil-weights')
     return 'export const '+weights+',locomotion='+JSON.stringify(JSON.parse(walking))+
       ',paceBytes='+JSON.stringify(pace.toString('base64'))+',timeSpec='+time
 },
 transform(code,id){
   const k=relative(join(root,'src'),id).split(sep).join('/')
   if(!Object.hasOwn(overlay,k))return
   files[k]=sha(code.replaceAll('\r\n','\n'))
   for(const [needle,edit] of overlay[k]){
      assert.equal(code.split(needle).length,2,'Changed app hook '+k+' '+needle)
      code=code.replace(needle,()=>edit)
   }
   return {code:(k.endsWith('.tsx')?imports:'')+code,map:null}
 }
}
const result=await build({root,base:'./',configFile:false,publicDir:false,logLevel:'error',
    plugins:[plugin],worker:{format:'es'},esbuild:{jsx:'automatic'},
    build:{write:false,emptyOutDir:false,copyPublicDir:false,target:'es2022',sourcemap:false,minify:true}})
assert.deepEqual(Object.keys(files).sort(),Object.keys(overlay).sort())
const chunks=result.output.filter(c=>c.type==='chunk')
const has=k=>chunks.some(c=>c.code.includes(k))
for(const k of ['StationMotion','station-motion','station-location','GPS 위치를 찾고 있어요','센서 비교 시험','JHPACE01'])
 assert(has(k),'Missing web dependency '+k)
assert(!has('node:fs')&&!has('node:crypto'))
for(const k of Object.keys(files))assert.equal(files[k],sha(readFileSync(join(root,'src',k),'utf8').replaceAll('\r\n','\n')))
const summary={files,pace:sha(pace),time:sha(time.replaceAll('\r\n','\n')),sources:{},
  chunks:chunks.length,buildOnly:true,packaged:false,device:false}
for(const k of ['PLAN.md','receiver.mjs','session.mjs','preview.mjs','bundle.mjs','bundle.py',
  '../landing_session/PLAN.md','../landing_session/landing.mjs','../landing_session/config.mjs',
  '../landing_session/walk.mjs','../mobile_links/links.mjs','../mobile_links/support.mjs',
  '../landing_session/locomotion.mjs','../landing_session/walk-lock.json','anchors.mjs',
  '../landing_session/shortening.mjs','axis.mjs','AXIS.md',
  '../link_evidence/view.mjs','../link_evidence/evidence.json','../link_evidence/verify.mjs',
  '../vertical_feed/live.mjs','../lift_causal/resources.json'])
 summary.sources[k]=sha(readFileSync(path(k),'utf8').replaceAll('\r\n','\n'))
writeFileSync(path('bundle.json'),JSON.stringify(summary,null,2)+'\n')
console.log('Isolated app renderer',chunks.length,'chunks,',Object.keys(files).length,'app hooks')

// Optional host-only check. The test entry is never an input to the app build.
if(process.argv[4]){
  const {spawnSync}=await import('node:child_process')
  const records=JSON.parse(readFileSync(0,'utf8'))
  assert.equal(records.length,42)
  const entryFile=path('renderer_entry.mjs').replaceAll('\\','/')
  const testPlugin={
    name:'mock-native-host',enforce:'pre',
    transform(code,id){
      if(id.replaceAll('\\','/')===entryFile)return imports+code.replace('/*EXACT_GANGNAM*/',gang).replace('/*EXACT_INTERCHANGE*/',interchange)
    }
  }
  const pieces=await build({root,configFile:false,base:'./',publicDir:false,logLevel:'error',
    plugins:[plugin,testPlugin],build:{write:false,emptyOutDir:false,copyPublicDir:false,
      rollupOptions:{input:entryFile,output:{codeSplitting:false}},target:'es2022',minify:true}})
  const js=pieces.output.filter(x=>x.type==='chunk')
  assert.equal(js.length,1)
  assert(js[0].code.includes('AUDIT_DONE'))
  assert(!has('AUDIT_DONE'))
  const run=spawnSync(join(root,'node_modules/electron/dist/electron.exe'),
    ['--user-data-dir='+process.argv[4],path('renderer.cjs')],{cwd:root,windowsHide:true,
    timeout:160000,encoding:'utf8',input:JSON.stringify({records,js:js[0].code}),maxBuffer:2**20})
  if(run.status!==0){
    console.error(run.status,run.error?.message,run.stdout?.slice(-235),run.stderr?.slice(-380))
    process.exit(1)
  }
  const row=run.stdout.split(/\r?\n/).find(s=>s.startsWith('AUDIT_DONE '))
  const counts=JSON.parse(row.slice(11))
  console.log(counts)
  assert(Object.values(counts).every(x=>Number.isSafeInteger(x)&&x>=0))
  const sources={}
  for(const k of ['renderer_entry.mjs','ClockReplay.java','native/MotionClock.java',
      'WEB_PLAN.md','bundle.json','web_test.py','renderer.cjs','../landing_session/exercise.mjs','door_test.mjs'])
    sources[k]=sha(readFileSync(path(k),'utf8').replaceAll('\r\n','\n'))
  writeFileSync(path('renderer.json'),JSON.stringify({sources,counts,hostJVM:true,
    simulatedInterface:true,realDevice:false,fieldVerified:false},null,2)+'\n')
  assert.equal(counts.frames,counts.origins*2*16)
  assert.equal(counts.missing,counts.origins*4)
  assert.equal(counts.starts,counts.stops)
  assert.equal(counts.earlyEnd+counts.failedOpen,0)
}
