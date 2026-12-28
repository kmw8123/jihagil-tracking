// Separate offline comparison. matrix.mjs executes and writes on import, so never import it.
import {readFileSync,writeFileSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {load} from '../../mobile_links/load.mjs'
import {gangnamConfig,interchangeConfig} from '../config.mjs'
import {decorate} from '../walk.mjs'
import {Axis} from '../../app_stream/axis.mjs'
import {levelCode} from '../../station_system/tracking.mjs'
import {Bridge,planarUnit} from '../../app_stream/receiver.mjs'
import {TimeModel} from '../../temporal_live/live.mjs'
import {decode} from '../../stride_bridge/live.mjs'
import {loadVertical} from '../../vertical_feed/live.mjs'
import {SlopeMotion} from './speed.mjs'

const location=file=>new URL(file,import.meta.url)
const read=file=>readFileSync(location(file),'utf8').replaceAll('\r\n','\n')
const sha=bytes=>createHash('sha256').update(bytes).digest('hex')
const count=(row,key)=>row[key]=(row[key]??0)+1
const ids={gangnam:'st-0222',ddp:'st-0205',wangsimni:'st-0208'}
const dist=(a,b)=>Math.hypot(a[0]-b[0],a[2]-b[2])
const pinned='9ef3eeac4d65280a6bd519c58bf0966971c6cc0576807ff611cd4b17d8922e1f'

// Exact static reproduction of the unexported generator. Checked against the pinned source.
export function stimulus(link,profile){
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

export function reference(){
  const text=read('../matrix.json')
  assert.equal(sha(text),pinned)
  const record=JSON.parse(text)
  for(const [path,digest] of Object.entries(record.sources))
    assert.equal(sha(read('../'+path)),digest,path)
  assert(read('../matrix.mjs').includes(stimulus.toString().replaceAll('\r\n','\n')))
  assert.deepEqual(record.profiles,['nominal','slow','flat','opposite','standing','inclined','half','fold','earlyPlateau'])
  return record
}

// A fresh feed per paired input. Copy only outputs consumed up to each clock.
function sharedFeed(model){
  const rows=[]
  return {newSession(){
    const feed=rows.length?null:model.newSession()
    let i=0
    return {update(batch){
      if(feed)rows.push(feed.update(batch))
      const e=rows[i++]
      assert.equal(e.seconds,batch.seconds)
      return {...e}
    },close(){feed?.close();assert.equal(i,rows.length)}}
  }}
}

function run(cfg,start,input,policy,feed,{pace,time,locomotion,weights}){
  const station=ids[cfg.key],local=cfg.open(start)
  const unit=planarUnit(station,local.point,{name:start.floor,code:levelCode(start.floor)},local)
  const diag={travelMm:0,alerts:0,walkingTicks:0,overlapTicks:0,maxCoveredMm:0,firstCommit:null}
  let distance=0
  const observe=({ms,e,result,delta,candidates})=>{
    distance+=Math.hypot(...delta)
    diag.alerts+=e.liftEvents.length
    diag.heightMm=Math.round(1000*e.heightM)
    if(e.walking)diag.walkingTicks++
    if(candidates.some(c=>c.classified&&c.compatible))diag.overlapTicks++
    for(const c of candidates)diag.maxCoveredMm=Math.max(diag.maxCoveredMm,Math.round(1000*(c.covered??0)))
    if(result.state==='arrived')diag.firstCommit??=ms
  }
  const stride=policy==='stride'||policy==='slope'
  const receiver=new Bridge({token:1,station,
    create:()=>({unit,pace,weights:time,heading:input.heading}),
    decorate:(w,s)=>{
      if(policy==='slope')w.sensor=new SlopeMotion(w.sensor,weights)
      return decorate(w,s,cfg,feed,{policy:stride?'bothEnds':policy,stride,
        axis:stride?new Axis():null,locomotion,observe})
    }})
  receiver.accept({token:1,kind:'start',baro:true})
  const output=[]
  for(const packet of input.events)output.push(...receiver.accept(packet))
  receiver.end()
  assert.equal(output.length,2*(input.duration+10)-1)
  diag.travelMm=Math.round(1000*distance)
  return {output,diag}
}

export function assess(link,profile,input,{output,diag}){
  const last=output.at(-1),commits=output.filter(o=>o.transition)
  const negative=!['nominal','slow','inclined'].includes(profile)
  const mapped=last.status==='mapped',same=mapped&&last.floor===link.to.floor
  const error=same?dist(last.point,link.to.point):Infinity
  const alarms=commits.length>0
  const right=commits.length===1&&commits[0].transition===link.kind&&commits[0].floor===link.to.floor
  const status=negative?alarms?'false':'held':!mapped?last.reason??last.status:
    !alarms?'stayed':!same?'wrongFloor':!right?'wrongKind':error>5?'off':'hit'
  return {status,hit:status==='hit',three:!negative&&right&&error<=3,alarms,
    early:commits.some(o=>o.ms<(input.duration+4)*1000),
    wrong:alarms&&(negative||!right),recovered:commits.some(o=>o.resolvedConflict),
    shortened:commits.some(o=>o.shortened),diag}
}

function tally(q,r){
  count(q,'trials');count(q,r.status)
  for(const k of ['three','early','alarms','recovered','shortened'])if(r[k])count(q,k)
  if(r.diag.alerts)count(q,'withAlerts')
}

export function accumulate(group,result){
  const {stride:before,slope:after,bothEnds}=result,prior=result.baseline??bothEnds
  const baseline=group.stride??={},candidate=group.slope??={}
  tally(baseline,before);tally(candidate,after)
  for(const [other,a,b] of [[bothEnds,'lostVsBothEnds','addedVsBothEnds'],[prior,'lostHits','addedHits']]){
    if(other.hit&&!before.hit)count(baseline,a)
    if(!other.hit&&before.hit)count(baseline,b)
  }
  if(!prior.alarms&&before.alarms&&!before.hit)count(baseline,'extraInvalid')
  const p=group.paired??={trials:0,retained:0,lost:0,gained:0,lostThree:0,wrong:0,early:0,
    unconfirmedAlarm:0,shorterTravel:0,lostReasons:{},gainedFrom:{}}
  p.trials++
  if(before.hit&&after.hit)p.retained++
  if(before.hit&&!after.hit){p.lost++;count(p.lostReasons,after.status)}
  if(!before.hit&&after.hit){p.gained++;count(p.gainedFrom,before.status)}
  if(before.three&&!after.three)p.lostThree++
  if(after.early)p.early++
  if(after.wrong)p.wrong++
  if(after.alarms&&!after.hit)p.unconfirmedAlarm++
  if(after.diag.travelMm<before.diag.travelMm)p.shorterTravel++
}

export function passes(p){
  return p.trials>0&&p.lost===0&&p.wrong===0&&p.early===0
}
function check(summary,historical,profiles){
  for(const profile of profiles){
    const {stride,slope,paired:p}=summary[profile]
    assert.deepEqual(stride,historical[profile].stride,profile)
    assert.equal(stride.trials,slope.trials);assert.equal(stride.trials,p.trials)
    assert.equal(p.retained+p.lost,stride.hit??0)
    assert.equal(p.retained+p.gained,slope.hit??0)
    assert.equal(p.early,slope.early??0)
    p.passed=passes(p)
  }
}

export function audit(result,old){
  assert.equal(result.fieldVerified,false)
  assert.equal(result.synthetic,true)
  assert.deepEqual(Object.keys(result.stations).sort(),Object.keys(ids).sort())
  for(const k of Object.keys(ids)){
    check(result.stations[k],old.stations[k],old.profiles)
    assert.deepEqual(result.first[k],old.first[k].stride)
  }
  check(result.total,old.total,old.profiles)
  for(const row of Object.values(result.total))assert.equal(row.paired.trials,116)
  return Object.values(result.total).every(row=>row.paired.passed)
}

function signatures(){
  return Object.fromEntries(['station.mjs','speed.mjs','../../temporal_live/live.mjs',
    '../../lift_causal/portable.mjs','../../door_pressure/efficient.mjs','../../carry_pressure/portable.mjs']
    .map(file=>[file,sha(read(file))]))
}
async function main(){
  const app=resolve(process.argv[2]),root=join(process.env.JIHAGIL_DATA,'vertical_modes')
  const historical=reference(),source=signatures()
  function appCheck(){
    for(const [file,hash] of Object.entries(JSON.parse(read('../../mobile_links/report.json')).source.app))
      assert.equal(sha(readFileSync(join(app,file))),hash,file)
  }
  appCheck()
  const files={'pace':process.argv[3],walk:join(root,'landing-walk-4s-v1.json'),
    slope:join(root,'landing-slope-v1.json'),causal:join(root,'lift-causal-v1.bin'),
    pressure:join(root,'lift-pressure-v1.bin')}
  const data=Object.fromEntries(Object.entries(files).map(([k,f])=>[k,readFileSync(f)]))
  const models=Object.fromEntries(Object.entries(data).map(([k,b])=>[k,sha(b)]))
  assert.equal(models.slope,JSON.parse(read('fit.json')).model)
  assert.equal(models.pace,JSON.parse(read('../../pace_transfer/portable.json')).digest)
  assert.equal(models.walk,JSON.parse(read('../walk-lock.json')).training.model)
  const model={time:new TimeModel(JSON.parse(read('../../temporal_vote/time.json'))),
    pace:decode(data.pace),locomotion:JSON.parse(data.walk),weights:JSON.parse(data.slope)}
  const vertical=await loadVertical(data.causal,data.pressure)
  const result={source,models,matrixSha256LF:pinned,synthetic:true,realDevice:false,
    fieldVerified:false,appMaps:true,stations:{},total:{},first:{},changed:[]}
  await load(app,()=>{},async (key,api)=>{
    const cfg=key==='gangnam'?
      gangnamConfig({floor:'G'},api.make,api.map,api.scene,api.surfaces.gangnamSurface,api.stationFareZoneAt):
      interchangeConfig(key,{p:[0,0,0]},api.engine,api.surfaces.interchangeSurface)
    const links=cfg.links.filter(l=>l.kind==='stairs')
    const first=links.find(l=>l.directionKnown&&!l.simulationOnly)
    const station=result.stations[key]={}
    for(const [index,link] of links.entries()){
      for(const profile of historical.profiles){
        const signal=stimulus(link,profile),feed=sharedFeed(vertical),row={}
        // Reference-only arms reproduce all original "added/lost" columns.
        const arms=['bothEnds','stride','slope']
        if(profile==='nominal'||profile==='slow')arms.unshift('baseline')
        for(const policy of arms)
          row[policy]=assess(link,profile,signal,run(cfg,link.from,signal,policy,feed,model))
        for(const target of [station,result.total])accumulate(target[profile]??={},row)
        const {stride:b,slope:c}=row
        if(link===first&&profile==='nominal')
          result.first[key]={status:b.status,expectedMm:Math.round(1000*dist(link.from.point,link.to.point)),...b.diag}
        if(b.hit!==c.hit||b.three!==c.three||c.wrong||c.early||(c.alarms&&!c.hit))
          result.changed.push({key,index,profile,from:b.status,to:c.status,early:c.early,wrong:c.wrong,
            lostThree:b.three&&!c.three,baseTravelMm:b.diag.travelMm,candidateTravelMm:c.diag.travelMm})
      }
    }
    check(station,historical.stations[key],historical.profiles)
    assert.deepEqual(result.first[key],historical.first[key].stride)
    console.log(key,...['nominal','slow','inclined'].map(p=>[station[p].stride.hit??0,station[p].slope.hit??0]))
  })
  appCheck()
  assert.deepEqual(signatures(),source)
  assert.equal(models.slope,JSON.parse(read('fit.json')).model)
  for(const [k,f] of Object.entries(files))assert.equal(sha(readFileSync(f)),models[k],k)
  result.mapGatePassed=audit(result,reference())
  const report=location('station.json')
  if(process.argv.includes('--save'))writeFileSync(report,JSON.stringify(result,null,2)+'\n')
  else assert.deepEqual(result,JSON.parse(readFileSync(report,'utf8')))
  console.log('mapGatePassed',result.mapGatePassed)
  for(const [profile,g] of Object.entries(result.total))
    console.log(profile,g.stride.hit??0,g.slope.hit??0,g.paired.lost,g.paired.gained,g.paired.wrong,g.paired.early)
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url)await main()
