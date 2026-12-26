// Inject local position estimates, never a target or the current route. Model coordinates only.
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {resolve,join} from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import {MapDisplay,cellSurface,levelCode,gap} from '../station_system/tracking.mjs'
import {hash,json} from '../station_system/source.mjs'

const study=import.meta.dirname,base=resolve(process.argv[2])
const variant=join(base,'artifacts/line1/dec26/pc-platform-guard')
const manifest=json(join(variant,'manifest.json'))
const before=json(join(variant,'before.json')),after=json(join(variant,'after.json'))
const modulePath=join(variant,'final.ts'),weightsFile=join(study,'../temporal_vote/time.json')
assert.equal(hash(readFileSync(modulePath)),manifest.files['final.ts'])
assert.equal(hash(readFileSync(join(variant,'manifest.json'))),after.sha)
const app=await import(pathToFileURL(modulePath))
const model=json(weightsFile)
const id=before.station,geometry=before.geometry
assert.equal(id,'st-1725')
assert.equal(geometry.edgeZ,after.shape.edgeZ)
assert.equal(geometry.crossings.length,16)
assert.equal(before.trace.bank,after.lift.bank)
const load=(folder,signatures)=>{
 const read=f=>readFileSync(join(folder,f))
 const files=['walk.json','scene.bin','surface.bin']
 for(const name of files)assert.equal(hash(read(name)),signatures[name])
 const v=read('surface.bin')
 return new app.StationSurface(json(join(folder,'walk.json')),v.buffer.slice(v.byteOffset,v.byteOffset+v.byteLength))
}
const prior=load(join(base,'public/line1-physical',id),Object.fromEntries(['walk.json','scene.bin','surface.bin'].map((f,i)=>[f,before.assets.split('/')[i]])))
const next=load(join(variant,id),manifest.extra[id].files)
const starts=[before.trace.begin,...geometry.crossings.map(({sideB:[x,y,z]})=>[x,y,z+2*prior.pitch])]
function check(map,where,dx,speed,perturb){
 const index=map.nearest(where,.051)
 assert(index>=0)
 const unit=cellSurface(app,map,index,before.trace.bank)
 const tracker=new MapDisplay(model,unit,0),level=levelCode(unit.floor)
 assert(Number.isFinite(level))
 const start=unit.point.slice()
 const input=[]
 for(let i=0;i<=8;i++)input.push([dx*i/8,-Math.min(2.25,i*speed)])
 for(let i=0;i<3;i++)input.push(input.at(-1))
 input.push(...input.slice(0,8).reverse(),[0,0],[0,0],[0,0])
 let outside=false,missed=0,badLevel=0,proposals=0,lagging=0
 for(const [tick,[u,v]] of input.entries()){
   const ms=500*tick,last=input[Math.max(0,tick-1)],old=unit.point.slice()
   const x=start[0]+u,z=start[2]+v
   const grid=tick%2?null:{tick,candidates:[[x,z,.85],[x+.4,z-.2,.15]]}
   const missing=perturb&&tick===4,wrong=perturb&&tick===6
   const r=tracker.step({station:unit.id,ms,sensorMs:missing?null:ms,
       base:[x,z,level+(wrong?1:0)],reference:level,delta:[u-last[0],v-last[1]],grid})
   assert(unit.paid&&unit.bank===before.trace.bank&&unit.accepts(level))
   if(missing||wrong){
     assert.equal(r.status,missing?'missing':'level_pending')
     assert.deepEqual(unit.point,old)
     if(missing)missed++
     else badLevel++
   }
   if(Number.isFinite(r.proposal))proposals++
   if(r.residual>1)lagging++
   outside||=unit.point[2]<geometry.edgeZ
 }
 return {outside,missed,badLevel,proposals,lagging,returned:gap(unit.point,start)<=.25}
}
function run(map){
 const stats={cases:0,outside:0,missed:0,badLevel:0,proposals:0,lagging:0,returned:0,fromLiftOutside:0}
 for(const [j,point] of starts.entries())for(const dx of [-.6,-.15,0,.15,.6])for(const speed of [.3,.75,1.5])for(const perturb of [false,true]){
   const result=check(map,point,dx,speed,perturb)
   stats.cases++
   for(const key of Object.keys(result))stats[key]+=Number(result[key])
   if(!j&&result.outside)stats.fromLiftOutside++
 }
 return stats
}
const old=run(prior),corrected=run(next)
assert(old.outside>0&&old.fromLiftOutside>0)
assert.equal(corrected.outside,0)
assert.equal(corrected.cases,old.cases)
assert.equal(corrected.missed*2,old.cases)
assert.equal(corrected.badLevel,corrected.missed)
const out={version:after.sha,study:hash(readFileSync(import.meta.filename)),model:hash(readFileSync(weightsFile)),
 tracker:hash(readFileSync(resolve(study,'../station_system/tracking.mjs'))),
 syntheticOnly:true,stationTracks:0,old,corrected}
const path=join(study,'result.json')
if(existsSync(path))assert.deepEqual(out,json(path))
else writeFileSync(path,JSON.stringify(out,null,2)+'\n',{flag:'wx'})
console.log({old,corrected})
