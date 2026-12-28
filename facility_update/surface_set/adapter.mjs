import {existsSync} from 'node:fs'
import {join} from 'node:path'
import {extended} from '../maps/pc.mjs'
import {strictPC} from '../strict_probe.mjs'
import {materials} from '../floor_labels/source.mjs'
import {validateExit} from '../consensus/landing.mjs'

const previous=new Set(['st-1017','st-1019','st-0158'])
const check=(ok,reason)=>{if(!ok)throw new Error(reason)}
const add=(a,k,n=1)=>a[k]=(a[k]??0)+n
const range=(p,q)=>Math.hypot(...p.map((x,i)=>x-q[i]))
const xy=(p,q)=>[q[0]-p[0],q[2]-p[2]]
const liftCount=r=>+!!r.entryLift+ +!!r.lift+ +!!r.bridgeLift+(r.publicLifts?.length??0)+(r.paidLifts?.length??0)

// Never give a model the grid's route dictionary, path fields or navigator.
export function blind(grid,label){
  const view={pitch:grid.pitch,manualRun:grid.manualRun,level(i){
    const p=grid.xyz(i)
    return label(grid.data.station,grid.floor(i),p[1],p[2])
  }}
  for(const k of ['walk','nearest','xyz','floor'])view[k]=grid[k].bind(grid)
  return Object.freeze(view)
}

// The 2 Hz synthetic stream uses motion only, independent of event labels.
export function stream(steps,rides) {
  const observations=[],truth=[],index=[],origin=steps[0]
  const emit=(p,delta,i)=>{
    check(Math.hypot(...delta)<=1.5 && p.every(Number.isFinite),'invalid-motion')
    const pressure=1000*Math.exp(-(p[1]-origin.point[1])/8434.5)
    observations.push({ms:observations.length*500,delta,pressure})
    truth.push(i===null?null:steps[i])
    if(i!==null)index[i]=observations.length-1
  }
  for(let n=0;n<7;n++)emit(origin.point,[0,0],0)
  for(let i=1;i<steps.length;){
    if(rides.has(i)){
      const frames=rides.get(i)
      check(frames.length>0&&range(frames.at(-1),steps[i].point)<1e-5,'bad-cabin')
      for(let j=0;j<frames.length;j+=15){
        const k=Math.min(frames.length,j+15)
        emit(frames[k-1],[0,0],k===frames.length?i:null)
      }
      i++
      continue
    }
    const p=steps[i-1].point,v=xy(p,steps[i].point)
    check(Math.hypot(...v)<=.16,'gap')
    let end=i
    while(end+1<steps.length && !rides.has(end+1) && end-i<3){
      const q=steps[end+1].point
      if(range(v,xy(steps[end].point,q))>1e-6||Math.abs(q[1]-p[1])>.55)break
      end++
    }
    emit(steps[end].point,xy(p,steps[end].point),end)
    while(i<=end)index[i++]=observations.length-1
  }
  for(let i=0;i<8;i++)emit(steps.at(-1).point,[0,0],steps.length-1)
  return {origin:{...origin,point:origin.point.slice()},observations,truth,index}
}

function physical(app,api,grid,map,probe,r,mode,cert){
  const nav=new api.StationNavigator(grid,r)
  let w=nav.begin
  const pose=w=>({point:w.point.slice(),floor:app.stationFloorLabel(map.station,grid.floor(w.i),w.point[1],w.point[2]),paid:w.paid>=0})
  const steps=[pose(w)],rides=new Map(),events=[]
  const evidence={nonLiftHeightSteps:0,treadSupported:0}
  check(w.paid<0,'paid-start')
  const path=nav.routeFrom(w,30000)
  check(path?.length>1&&path[0]===w.i&&path.at(-1)===nav.goal,'no-path')
  for(const i of path.slice(1)){
    const before=w,l=nav.activeLift(w),at=steps.length
    if(l&&l.upper===w.i&&l.lower===i){
      check(mode==='elevator','normal-lift')
      w=nav.board(w)
      check(w.ride,'boarding')
      const frames=[],expected=Math.ceil(30*(3+api.cabinSeconds(nav.liftInfo(w))))
      while(w.ride){
        const p=w.point
        w=nav.rideTick(w,1/30)
        frames.push(w.point.slice())
        check(range(p,w.point)<.42&&frames.length<=expected+1,'cabin-jump')
      }
      check(w.paid===before.paid&&frames.length>=Math.max(150,expected-1),'cabin-clock')
      rides.set(at,frames)
      const fits=(e,s)=>e.floor===s.floor&&e.paid===s.paid&&range(e.point,s.point)<1e-5
      const pairs=map.links.filter(t=>t.kind==='elevator'&&t.eligible&&t.directionKnown&&
        fits(t.from,steps.at(-1))&&fits(t.to,pose(w)))
      const link=pairs.length===1&&validateExit(probe,pairs[0],[])?pairs[0]:null
      events.push({at,kind:'elevator',link})
    }else{
      const p=grid.xyz(i),d=xy(w.point,p),m=Math.hypot(...d)
      check(m<=.16,'gap')
      if(nav.stepFree)check(Math.abs(w.point[1]-p[1])<=.06501,'step-free-rise')
      w=nav.advance(w,...d,m)
      if(grid.manualRun?.[i])evidence.manualRun=true
      const dy=Math.abs(w.point[1]-before.point[1])
      if(dy>.005){
        evidence.nonLiftHeightSteps++
        if(cert.tread&&(cert.tread(before.i)||cert.tread(w.i)))evidence.treadSupported++
      }
      if(steps.at(-1).floor!==pose(w).floor){
        evidence.walkFloorChange=true
        if(dy<.001)evidence.levelAtSameHeight=true
      }
      if(w.paid!==before.paid){
        check(w.paid===nav.bank&&r.gates.includes(nav.bank)&&before.paid<0,'wrong-bank')
        check(Math.abs(api.offset(w.point,grid.data.gates[nav.bank])[1])<.5,'gate-clearance')
        const hit=probe(steps.at(-1),[w.point])
        const links=map.links.filter(t=>t.kind==='gate'&&t.directionKnown&&t.eligible&&
          t.bankIndex===w.paid&&!t.from.paid&&t.to.paid&&hit?.hits.length===1&&
          hit.hits[0].bankId===t.bankId&&hit.paid===true)
        events.push({at,kind:'gate',bankIndex:w.paid,link:links.length===1?links[0]:null})
      }
      if(w.transferred&&!before.transferred)events.push({at,kind:'transfer'})
    }
    check(w.i===i,'blocked')
    steps.push(pose(w))
  }
  check(w.arrived&&w.i===nav.goal&&w.paid===nav.bank,'goal')
  check(events.filter(e=>e.kind==='gate').length===1,'gate-count')
  check(events.filter(e=>e.kind==='transfer').length===Number(!!nav.needsTransfer),'transfer-count')
  check(rides.size===liftCount(r),'ride-count')
  const {index,...sim}=stream(steps,rides)
  for(const e of events)e.sample=index[e.at]
  // Inventory endpoint proximity is diagnostic only, not a stair label.
  const near=(s,e)=>s.paid===e.paid&&s.floor===e.floor&&range(s.point,e.point)<=.25
  const pairs=map.links.filter(l=>l.eligible&&l.directionKnown&&['stairs','escalator'].includes(l.kind)&&
    steps.some((s,i)=>near(s,l.from)&&steps.slice(i+1).some(t=>near(t,l.to))))
  for(const p of pairs)evidence[p.kind+'Pair']=true
  return {...sim,events,evidence,flightPair:pairs.length>0,steps:steps.length-1,landing:!!r.nativeLanding}
}

export async function visitSet(root,onTrace,{ids,perMode=1,progress}={}){
  check(Number.isInteger(perMode)&&perMode>0,'positive-limit')
  const report={menu:105,mobile:3,previous:previous.size,scope:99,stations:{},inventory:{},records:{},
    normal:{},elevator:{},failures:{},material:{}}
  const visit=async(app,grid,map)=>{
    if(previous.has(map.station)||(ids&&!ids.includes(map.station)))return
    add(report.stations,'visited')
    if(!map.scene||!map.pinned){add(report.stations,'changed');return}
    add(report.stations,map.source)
    const api=await app.load('domain/physicalWalk'),probe=strictPC(app,grid,map)
    for(const k of ['gate','stairs','escalator','elevator']){
      const links=map.links.filter(l=>l.kind===k)
      if(links.length)add(report.inventory,k)
      if(links.some(l=>l.eligible&&l.directionKnown))add(report.inventory,k+'Eligible')
    }
    let cert={tread:null,local:[]}
    const dir=join(root,'research/line1')
    if(existsSync(join(dir,'smap',map.station,'decoded-geometry.json'))&&
       existsSync(join(dir,'official-plans/source',map.station+'-facilities.json'))){
      try{cert=materials(root,grid,map);add(report.material,'processed')}
      catch(err){if(err.message==='Source mismatch')add(report.material,'mismatch');else throw err}
    }else add(report.material,'missing')
    if(cert.tread)add(report.material,'tread')
    if(cert.local.length)add(report.material,'local')
    const data={normal:[],elevator:[]},menu=await app.loadWalkRoutes(map.station)
    add(report.records,'raw',Object.keys(grid.data.routes).length)
    for(const {id,boarding:b} of menu){
      if(!b)continue
      add(report.records,'published')
      if(app.exitClosures.some(c=>c.station===map.station&&c.exit===b.exit)){add(report.records,'closed');continue}
      const r=grid.data.routes[id]
      if(!r||r.reason||!r.start||!r.target||!r.gates?.length){add(report.records,'incomplete');continue}
      const mode=b.mode==='elevator'?'elevator':'normal'
      if(mode==='normal'&&liftCount(r)){add(report.records,'normalLiftRejected');continue}
      data[mode].push({r,id,rank:4*Number(!liftCount(r))+2*Number(!!r.nativeLanding)+Number(!!r.requiresTransfer)})
    }
    let modes=0
    for(const mode of ['normal','elevator']){
      const out=report[mode],pool=data[mode]
      if(pool.length)add(out,'stations')
      add(out,'records',pool.length)
      pool.sort((a,b)=>a.rank-b.rank||(a.id<b.id?-1:a.id>b.id?1:0))
      let n=0
      for(const {r} of pool){
        add(out,'attempts')
        let row
        try{row=physical(app,api,grid,map,probe,r,mode,cert)}
        catch(err){
          if(!/^[a-z-]+$/.test(err.message))throw err
          add(report.failures,err.message)
          continue
        }
        add(out,'walked')
        add(out,'steps',row.steps)
        if(row.landing)add(out,'nativeLanding')
        if(row.flightPair)add(out,'flightPair')
        for(const [k,v] of Object.entries(row.evidence))add(out,k,Number(v))
        if(row.evidence.nonLiftHeightSteps>0)add(out,'nonLiftHeightWalks')
        if(row.evidence.treadSupported>0)add(out,'treadWalks')
        if(row.events.every(e=>e.link))add(out,'strictGateAndRides')
        const lifts=row.events.filter(e=>e.kind==='elevator')
        if(lifts.length)add(out,'rode')
        add(out,'rides',lifts.length)
        add(out,'pairedRides',lifts.filter(e=>e.link).length)
        if(row.events.some(e=>e.kind==='gate'&&e.link))add(out,'pairedGate')
        if(row.events.some(e=>e.kind==='transfer'))add(out,'transfer')
        await onTrace({map,grid:blind(grid,app.stationFloorLabel),probe,cert,mode,...row})
        if(++n>=perMode)break
      }
      if(n){modes++;add(out,'passedStations')}
    }
    add(report.stations,['none','one','both'][modes])
    await progress?.(report)
  }
  for await(const row of extended(root,ids?.length===1?ids[0]:null,visit))void row
  return report
}
