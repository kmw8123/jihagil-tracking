// Synthetic displacement replay. The goal and truth are available to scoring only.
import {resolve,join} from 'node:path'
import {pathToFileURL} from 'node:url'
import {readFileSync,existsSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {hash,json} from '../station_system/source.mjs'
import {rotate,buildingAxis,HeadingBias} from './bias.mjs'
import {MotionGuard} from './guard.mjs'
const base=resolve(process.argv[2],'artifacts/line1/dec26')
const src=join(base,'pc-platform-curve')
const harness=join(base,'stair-zones')
const get=(dir,name)=>import(pathToFileURL(join(dir,name)))
const {StationSurface,StationNavigator}=await get(src,'final.ts')
const {root,trialFiles}=await get(src,'local.mjs')
const {prepare}=await get(harness,'live.mjs')
const {Adjusted}=await get(harness,'adjust.mjs')
const stamp=file=>hash(readFileSync(file))
const dependencies=['manifest.json','final.ts','local.mjs'].map(n=>stamp(join(src,n)))
const cases=json(join(harness,'routes.json')).rows
const stampFixture=['live.mjs','xy.mjs','adjust.mjs','routes.json'].map(n=>stamp(join(harness,n)))
const out={guard:stamp(join(import.meta.dirname,'guard.mjs')),plan:stamp(join(import.meta.dirname,'COMPETE.md')),input:dependencies,fixture:stampFixture,method:stamp(join(import.meta.dirname,'bias.mjs')),
  script:stamp(import.meta.filename),syntheticOnly:true,stationTracks:0,stations:0,menus:0,
  stationsWithAxis:0,missingAxis:0,results:{}}
const scenarios={zero:0,positive:3,negative:-3,varied:null,curve:null,interrupted:null}
function labels(s,path){
 const truth=[]
 for(const [j,f] of s.data.stairs.entries()){
  const [x,y,z]=f.a,[X,Y,Z]=f.b,l=Math.hypot(X-x,Z-z)
  if(!f.rebuilt||!f.width||l<.1||Math.abs(Y-y)<.5)continue
  let first=null
  for(let k=0;k<=path.length;k++){
   const i=path[k]
   if(k<path.length&&s.noStepFreeRun?.[i]){
    const [u,h,v]=s.xyz(i),a=u-x,b=v-z,t=(a*(X-x)+b*(Z-z))/(l*l)
    if(t>0&&t<1&&Math.abs(a*(Z-z)-b*(X-x))<=l*f.width/2+.0001&&Math.abs(y+t*(Y-y)-h)<.004){
     first??=k;continue
    }
   }
   if(first===null)continue
   const dy=s.xyz(path[k-1])[1]-s.xyz(path[first])[1]
   if(Math.abs(dy)>=.5*Math.abs(Y-y))truth.push({first,last:k-1,flight:j,dir:dy>0?'up':'down'})
   first=null
  }
 }
 return truth
}
function randomizer(seed){
 let i=seed
 return ()=>{i=(Math.imul(i,1664525)+1013904223)>>>0;return i/4294967296}
}
function simulate(map,path,mode,seed){
 const rand=randomizer(seed)
 const injected=scenarios[mode]
 const seq=[]
 let tail=null
 for(let k=0;k<path.length-1;k+=4){
  const end=Math.min(k+4,path.length-1)
  const [x,,z]=map.xyz(path[k]),[X,,Z]=map.xyz(path[end])
  const theta=mode==='curve'?1.7+.5*Math.sin(k/180+seed):injected??(4.5*Math.sin(k/180+seed)+6*(rand()-.5))
  const scale=mode!=='curve'&&injected===null?1+.12*(rand()-.5):1
  let [a,b]=rotate(scale*(X-x),scale*(Z-z),theta*Math.PI/180)
  if(mode==='curve'){
    if(tail){a=.65*a+.35*tail[0];b=.65*b+.35*tail[1]}
    tail=[a,b]
  }
  const gap=mode==='interrupted'&&k>=120&&k<124
  seq.push({time:end*125,dx:gap?null:a,dz:gap?null:b})
 }
 return seq
}
function replay(ctx,start,seq,axis,kind){
 const projector=kind==='guarded'?new MotionGuard(()=>new Adjusted(ctx,start),axis):new Adjusted(ctx,start)
 const estimator=new HeadingBias(axis)
 const frames=[]
 for(const {time,dx,dz} of seq){
  const moved=kind==='corrected'?estimator.push(time,dx,dz):[dx,dz]
  const batch=projector.push(time,...(moved??[null,null]))
  const w=projector.w
  frames.push({events:batch.filter(e=>e.entered),cell:w.i,point:w.point.slice(),
    available:projector.located,correction:kind==='guarded'?projector.trust:kind==='corrected'&&estimator.reliable})
 }
 return frames
}
function score(map,truth,path,frames){
 const found=new Set()
 let total=0,hit3=0,hit5=0,miss=0,extra=0,flat=0,opposite=0,active=0
 const at=i=>map.cells[4*i+3]
 for(const [index,f] of frames.entries()){
  const start=index*4,end=Math.min(start+4,path.length-1)
  for(const e of f.events){
   const event=truth.find(q=>start<=q.last&&end>=q.first&&q.flight===e.flight&&!found.has(q))
   if(event&&event.dir===e.direction){found.add(event);continue}
   extra++
   if(event)opposite++
   if(path.slice(Math.max(0,start-6),end+1).every(i=>!map.noStepFreeRun?.[i]&&Math.abs(map.xyz(i)[1]-map.xyz(path[end])[1])<=.065))flat++
  }
  total++
  active+=Number(f.correction)
  if(!f.available){miss++;continue}
  const cell=path[end]
  if(at(cell)!==at(f.cell))continue
  const [x,,z]=map.xyz(cell),r=Math.hypot(x-f.point[0],z-f.point[2])
  hit3+=Number(r<=3);hit5+=Number(r<=5)
 }
 const terminal=frames.at(-1)
 return {menus:1,expected:truth.length,correct:found.size,extra,flat,opposite,total,hit3,hit5,miss,active,
         wrongEnd:Number(!terminal?.available||terminal.cell!==path.at(-1))}
}
function accumulate(name,values){
 const stats=out.results[name]??={}
 for(const [k,n] of Object.entries(values))stats[k]=(stats[k]??0)+n
}
for(const rec of cases){
 const id=rec.id
 const [raw,binary]=['walk.json','surface.bin'].map(file=>{
   const key='line1-physical/'+id+'/'+file
   return readFileSync(trialFiles[key]??resolve(root,'public',key))
 })
 assert.deepEqual([hash(raw),hash(binary)],rec.digests)
 const doc=JSON.parse(raw)
 assert.equal(doc.station,id)
 const map=new StationSurface(doc,binary.buffer.slice(binary.byteOffset,binary.byteOffset+binary.byteLength))
 const paths=rec.selected.map(name=>{
   const navigator=new StationNavigator(map,doc.routes[name])
   const path=navigator.routeFrom(navigator.begin,30000)
   assert.equal(path.at(-1),navigator.goal)
   return path
 })
 Object.defineProperty(doc,'routes',{get(){throw Error('Route leakage')}})
 const ctx=prepare(map)
 const axis=buildingAxis([...doc.stairs,...doc.escalators].map(({a,b})=>[b[0]-a[0],b[2]-a[2]]))
 out.stations++
 if(new HeadingBias(axis).enabled)out.stationsWithAxis++
 else out.missingAxis++
 for(const path of paths){
  out.menus++
  const truth=labels(map,path)
  for(const mode of Object.keys(scenarios)){
   const seq=simulate(map,path,mode,1703+out.menus)
   for(const kind of ['adjusted','corrected','guarded']){
    const frames=replay(ctx,path[0],seq,axis,kind)
    accumulate(mode+'_'+kind,score(map,truth,path,frames))
   }
  }
 }
 if(out.stations%20===0)console.log(out.stations)
}
const totals=Object.values(out.results)
assert.equal(out.stations,102);assert.equal(out.menus,204)
assert(totals.every(r=>r.expected===totals[0].expected&&r.total===totals[0].total))
out.keep=['zero','positive','negative','varied'].every(name=>{
 const a=out.results[name+'_adjusted'],b=out.results[name+'_guarded']
 return b.correct>=a.correct+(name==='zero'?0:1)&&b.extra<=a.extra&&b.hit5>=a.hit5+(name==='zero'?0:1)
})
const path=join(import.meta.dirname,'competition.json')
if(existsSync(path))assert.deepEqual(out,json(path))
else writeFileSync(path,JSON.stringify(out,null,2)+'\n',{flag:'wx'})
console.log('Competition',out.keep)
