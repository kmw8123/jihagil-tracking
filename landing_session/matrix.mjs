// Full raw synthetic runs on the app's real surfaces, separate from field scores.
import {readFileSync,writeFileSync} from 'node:fs'
import {resolve,join} from 'node:path'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {load} from '../mobile_links/load.mjs'
import {gangnamConfig,interchangeConfig} from './config.mjs'
import {decorate} from './walk.mjs'
import {Axis} from '../app_stream/axis.mjs'
import {levelCode} from '../station_system/tracking.mjs'
import {Bridge,planarUnit} from '../app_stream/receiver.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {decode} from '../stride_bridge/live.mjs'
import {loadVertical} from '../vertical_feed/live.mjs'

const path=file=>new URL(file,import.meta.url)
const read=file=>readFileSync(path(file),'utf8')
const app=resolve(process.argv[2])
const sha=b=>createHash('sha256').update(b).digest('hex')
const paceBytes=readFileSync(process.argv[3])
assert.equal(sha(paceBytes),JSON.parse(read('../pace_transfer/portable.json')).digest)
const root=join(process.env.JIHAGIL_DATA,'vertical_modes')
const locomotion=readFileSync(join(root,'landing-walk-4s-v1.json'))
assert.equal(sha(locomotion),JSON.parse(read('walk-lock.json')).training.model)
const walkModel=JSON.parse(locomotion),pace=decode(paceBytes)
const weights=new TimeModel(JSON.parse(read('../temporal_vote/time.json')))
const vertical=await loadVertical(...['causal','pressure'].map(k=>readFileSync(join(root,'lift-'+k+'-v1.bin'))))
const ids={gangnam:'st-0222',ddp:'st-0205',wangsimni:'st-0208'}
const dist=(a,b)=>Math.hypot(a[0]-b[0],a[2]-b[2])
const count=(row,name)=>row[name]=(row[name]??0)+1
const profiles=['nominal','slow','flat','opposite','standing','inclined','half','fold','earlyPlateau']
const policies=['baseline','distant','bothEnds','mute','stride']
const arms=profile=>['nominal','slow'].includes(profile)?policies:['bothEnds','stride']
const keys=['matrix.mjs','CONFLICT.md','CONFLICT_NEAR.md','STRIDE.md','shortening.mjs','landing.mjs','walk.mjs','locomotion.mjs',
  '../app_stream/axis.mjs','../app_stream/AXIS.md',
  'walk-lock.json','walk-port.json','config.mjs','../mobile_links/links.mjs','../mobile_links/load.mjs',
  '../mobile_links/support.mjs','../mobile_links/report.json','../app_stream/receiver.mjs',
  '../vertical_feed/live.mjs','../lift_causal/resources.json','../station_system/tracking.mjs',
  '../imu_bridge/live.mjs','../imu_bridge/input.mjs','../phone_motion/live.mjs','../phone_ticks/live.mjs',
  '../temporal_vote/time.json','../stride_bridge/live.mjs']
const stamp=()=>Object.fromEntries(keys.map(k=>[k,sha(read(k).replaceAll('\r\n','\n'))]))
const sources=stamp()
for(const [file,hash] of Object.entries(JSON.parse(read('../mobile_links/report.json')).source.app))
  assert.equal(sha(readFileSync(join(app,file))),hash,file)
function stimulus(link,profile){
  const a=link.from.point,b=link.to.point
  const slow=profile==='slow'||profile==='inclined'
  const duration=Math.max(5,Math.ceil(dist(a,b)/(slow?.8:1.1)))
  const heading=Math.atan2(b[2]-a[2],b[0]-a[0])+(profile==='inclined'?Math.PI/60:0)
  const dy=(b[1]-a[1])*(profile==='flat'?0:profile==='opposite'?-1:1)
  const events=[]
  for(let i=1;i<=10*(duration+10);i++){
    const rows=[]
    for(let j=i*4-3;j<=i*4;j++){
      const t=j/40,ns=j*25e6,u=Math.max(0,Math.min(1,(t-4)/duration))
      const half=profile==='half'||profile==='earlyPlateau'
      const z=9.81+(profile!=='standing'&&u>0&&u<(half?.5:1)?1.6*Math.sin(2*Math.PI*t*(slow?1.45:1.8)):0)
      const f=profile==='half'?Math.min(u,.5):profile==='fold'?Math.min(u,1-u):profile==='earlyPlateau'?Math.min(1,u*2):u
      const h=f*dy+(profile==='inclined'?.20*f+.075*Math.sin(t*1.2):0)
      const p=1e5*Math.exp(-h/8434.5)
      const yaw=profile==='fold'?Math.PI*Math.min(1,Math.max(0,t-4-duration*.5+.5)):0
      const rate=yaw>0&&yaw<Math.PI?-Math.PI:0
      for(const [id,v] of [['acc',[0,0,z]],['gyro',[0,0,rate]],['rotation',[0,0,-Math.sin(yaw/2),Math.cos(yaw/2)]],['baro',[p]]])
        rows.push([ns,ns,id,v])
    }
    events.push({token:1,kind:'batch',untilNs:i*1e8,rows})
  }
  return {events,heading,duration}
}

// Values are computed once using the original vertical model. Every arm
// still has its own receiver, clock, speed regressor, map and classifier.
function recording(){
  const history=[]
  return muted=>({newSession(){
    let i=0
    const first=!history.length,feed=first?vertical.newSession():null
    return {update(batch){
      if(first)history.push(feed.update(batch))
      const e=history[i++]
      assert.equal(e.seconds,batch.seconds)
      return muted?{...e,liftEvents:[],liftDirection:0}:{...e}
    },close(){feed?.close();assert.equal(i,history.length)}}
  }})
}
function run(cfg,start,input,policy,feed){
  const station=ids[cfg.key],floor=start.floor,local=cfg.open(start)
  const unit=planarUnit(station,local.point,{name:floor,code:levelCode(floor)},local)
  const diag={distance:0,alerts:0,activeTicks:0,overlapTicks:0,maxCovered:0,firstCommit:null}
  function observe({ms,e,result,delta,candidates}){
    diag.distance+=Math.hypot(...delta)
    last=Math.hypot(...delta)
    diag.alerts+=e.liftEvents.length
    diag.height=e.heightM
    if(e.walking)diag.activeTicks++
    if(candidates.some(c=>c.classified&&c.compatible))diag.overlapTicks++
    for(const c of candidates)diag.maxCovered=Math.max(diag.maxCovered,c.covered??0)
    if(result.state==='arrived')diag.firstCommit??=ms
  }
  const bridge=new Bridge({token:1,station,create:()=>({unit,pace,weights,heading:input.heading}),
      decorate:(w,s)=>decorate(w,s,cfg,feed,{policy:policy==='mute'?'baseline':policy==='stride'?'bothEnds':policy,
        stride:policy==='stride',axis:policy==='stride'?new Axis():null,locomotion:walkModel,observe})})
  bridge.accept({token:1,kind:'start',baro:true})
  const output=[]
  let last
  for(const packet of input.events){
    const before=unit.point.slice(),fare=unit.paid
    try{output.push(...bridge.accept(packet))}
    catch(err){console.log({station,policy,at:packet.untilNs/1e9,ms:output.at(-1)?.ms,
       beforeState:output.at(-1)?.status,step:dist(before,unit.point),fareChanged:fare!==unit.paid,
       prevTravel:diag.distance,gesture:last});throw err}
  }
  bridge.end()
  assert.equal(output.length,2*(input.duration+10)-1)
  return {output,diag}
}
function assess(link,profile,input,{output,diag}){
  const last=output.at(-1),commit=output.filter(r=>r.transition)
  const mapped=last.status==='mapped'
  const same=mapped&&last.floor===link.to.floor
  const error=same?dist(last.point,link.to.point):Infinity
  const right=commit.length===1&&commit[0].transition===link.kind&&commit[0].floor===link.to.floor
  const negative=!['nominal','slow','inclined'].includes(profile)
  const alarms=commit.length>0
  const early=commit.some(r=>r.ms<(input.duration+4)*1000)
  const status=negative?alarms?'false':'held':!mapped?last.reason??last.status:
    !alarms?'stayed':!same?'wrongFloor':!right?'wrongKind':error>5?'off':'hit'
  return {status,hit:status==='hit',three:!negative&&right&&error<=3,early,alarms,
    recovered:commit.some(r=>r.resolvedConflict),shortened:commit.some(r=>r.shortened),diag}
}

const report={sources,appMaps:true,synthetic:true,fieldVerified:false,realDevice:false,
 policies,profiles,stations:{},total:{},first:{}}
const summarize=(target,mode,results)=>{
  const base=results.baseline??results.bothEnds
  const group=target[mode]??={}
  for(const [policy,r] of Object.entries(results)){
    const q=group[policy]??={}
    count(q,'trials');count(q,r.status)
    for(const k of ['three','early','alarms','recovered','shortened'])if(r[k])count(q,k)
    if(results.bothEnds.hit&&!r.hit)count(q,'lostVsBothEnds')
    if(r.hit&&!results.bothEnds.hit)count(q,'addedVsBothEnds')
    if(base.hit&&!r.hit)count(q,'lostHits')
    if(r.hit&&!base.hit)count(q,'addedHits')
    if((!base.alarms&&r.alarms)&&!r.hit)count(q,'extraInvalid')
    if(r.diag.alerts)count(q,'withAlerts')
  }
}

await load(app,()=>{},async (key,api)=>{
  const s=api.surfaces
  const cfg=key==='gangnam'?gangnamConfig(nullOrigin(),api.make,api.map,api.scene,s.gangnamSurface,api.stationFareZoneAt):
    interchangeConfig(key,{p:[0,0,0]},api.engine,s.interchangeSurface)
  function nullOrigin(){return {floor:'G'}}
  const first=cfg.links.find(l=>l.kind==='stairs'&&l.directionKnown&&!l.simulationOnly)
  const station=report.stations[key]={}
  for(const link of cfg.links.filter(l=>l.kind==='stairs')){
    for(const profile of profiles){
      const input=stimulus(link,profile),reuse=recording(),results={}
      for(const policy of arms(profile)){
        const output=run(cfg,link.from,input,policy,reuse(policy==='mute'))
        results[policy]=assess(link,profile,input,output)
      }
      summarize(station,profile,results);summarize(report.total,profile,results)
      if(link===first&&profile==='nominal'){
        report.first[key]=Object.fromEntries(policies.map(p=>{
          const {diag:d,status}=results[p]
          return [p,{status,expectedMm:Math.round(1000*dist(link.from.point,link.to.point)),
              travelMm:Math.round(1000*d.distance),heightMm:Math.round(1000*d.height),
              alerts:d.alerts,walkingTicks:d.activeTicks,overlapTicks:d.overlapTicks,
              maxCoveredMm:Math.round(1000*d.maxCovered),firstCommit:d.firstCommit}]
        }))
        console.log(key,report.first[key].baseline,report.first[key].bothEnds)
      }
    }
  }
  console.log(key,station.nominal.bothEnds)
})
assert.deepEqual(stamp(),sources)
for(const profile of profiles)for(const policy of arms(profile))assert.equal(report.total[profile][policy].trials,116)
writeFileSync(path('matrix.json'),JSON.stringify(report,null,2)+'\n')
console.log(JSON.stringify(report.total))
