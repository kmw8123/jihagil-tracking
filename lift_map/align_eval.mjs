import {AlignedMapLift} from './aligned.mjs'
import {source as loadApp} from '../station_system/source.mjs'
import {primary,extended} from '../station_system/inventory.mjs'
import {MapDisplay,levelCode,gap} from '../station_system/tracking.mjs'
import {catalog} from '../lift_link/catalog.mjs'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {MapLift} from './adapter.mjs'

const {activities:packets,up,down}=JSON.parse(readFileSync(0,'utf8'))
const lifts=packets.filter(v=>v.direction!==0)
const source={update(ms,batch){return batch.events}}
let policy='baseline'
function make(links){return policy==='baseline'?new MapLift(links,source):new AlignedMapLift(links,source,policy)}
function trial(row,at,{extend=false,disrupt=null}={}){
  const d=row.direction,id='time-only'
  const from={floor:'1F',point:[0,0,0]}
  const to={floor:d===1?'2F':'B1',point:[8,d*4,0]}
  const begin={...from,id,paid:false}
  const link={from,to,id,paid:false,approachable:()=>true,arrival:()=>({...to,id,paid:false})}
  const gate=make([link])
  const batches=new Map()
  for(const [i,d,h] of row.events){
    if(!batches.has(i))batches.set(i,[])
    batches.get(i).push({direction:d,height:h})
  }
  const n=extend?Math.max(row.ticks,at+4):row.ticks
  for(let i=0;i<n;i++){
    const ms=i*500
    const pos=i<at?[0,0,1]:[8,0,d===1?2:-1]
    const sensors={events:batches.get(i)??[],independent:{source:'external-position',ms,position:[...pos]}}
    let surface=begin,time=ms
    if(disrupt && i===row.events[0][0]+1){
      if(disrupt==='leave')surface={...begin,point:[3,0,0]}
      if(disrupt==='opposite')sensors.events=[{direction:-d,height:null}]
      if(disrupt==='missing')time=null
    }
    if(disrupt==='external' && i>=at)sensors.independent.position[0]+=5
    if(disrupt==='expiredFix' && i>=at)sensors.independent.ms-=500
    if(disrupt==='wrongLevel' && i>=at)sensors.independent.position[2]=5
    const outcome=gate.advance(surface,ms,time,pos,sensors)
    if(outcome){
      assert(outcome.id===id && outcome.floor===to.floor && i>=at+1)
      return true
    }
  }
  return false
}

function compare(list){
  const result={n:list.length,arrived:0,noSignal:0,oppositeOnly:0,afterLanding:0,
    expired:0,other:0}
  for(const row of list){
    const at=Math.max(2,row.ticks-4)
    const matching=row.events.filter(v=>v[1]===row.direction)
    let cause
    if(trial(row,at))cause='arrived'
    else if(!row.events.length)cause='noSignal'
    else if(!matching.length)cause='oppositeOnly'
    else if(matching[0][0]>at)cause='afterLanding'
    else if(matching.every(([i,d,h])=>i+8<at+(h===null?2:1)))cause='expired'
    else cause='other'
    result[cause]++
  }
  return result
}

function fraction(ratio){
  const r={n:lifts.length,arrived:0,up:0,down:0}
  for(const row of lifts){
    const at=Math.floor((row.ticks-1)*ratio)
    if(trial(row,at)){
      r.arrived++
      r[row.direction>0?'up':'down']++
    }
  }
  return r
}

function offset(seconds){
  const r={n:lifts.length,noSignal:0,preStart:0,afterRecording:0,sourceObserved:0,
    extendPositions:0,pressureExtended:0,inertialExtended:0}
  for(const row of lifts){
    if(!row.events.length){r.noSignal++;continue}
    const at=row.events[0][0]+2*seconds
    if(at<1){r.preStart++;continue}
    if(at>=row.ticks)r.afterRecording++
    r.sourceObserved+=Number(trial(row,at))
    if(trial(row,at,{extend:true})){
      r.extendPositions++
      r[row.events[0][2]===null?'inertialExtended':'pressureExtended']++
    }
  }
  return r
}

function control(mode,delay){
  const r={n:0,opens:0,pressure:0,inertial:0}
  for(const row of packets){
    if(!row.events.length)continue
    const [i,d,h]=row.events[0]
    if(i+2*delay<1)continue
    const fixture={ticks:i+Math.max(0,2*delay)+4,direction:d,events:[row.events[0]]}
    r.n++
    if(trial(fixture,i+2*delay,{disrupt:mode})){
      r.opens++
      r[h===null?'inertial':'pressure']++
    }
  }
  return r
}

function replay(){
  const noTransfer=packets.filter(r=>!r.direction)
  let erroneous=0
  for(const r of noTransfer.filter(r=>r.events.length)){
    const mock={...r,direction:r.events[0][1]}
    erroneous+=Number(trial(mock,r.ticks+1))
  }
  return {ideal:compare(lifts),other:{n:noTransfer.length,erroneous},
    fraction:Object.fromEntries([25,50,75,90].map(n=>[n,fraction(n/100)])),
    offset:Object.fromEntries([-4,-2,-1,-.5,0,.5,1,2,3,4,6,8,12].map(n=>[n,offset(n)])),
    carry:{leave:control('leave',2),opposite:control('opposite',2),missing:control('missing',2),
           short2:control('wait',2),wait5:control('wait',5),wait8:control('wait',8),wait30:control('wait',30)},
    falseEarly:{wrongXY:control('external',-.5),wrongFloor:control('wrongLevel',-.5),
               stale:control('expiredFix',-.5),bothWrong:control('wrongPosition',-.5)}}
}

const weights=JSON.parse(readFileSync(new URL('../temporal_vote/time.json',import.meta.url)))
const prev=JSON.parse(readFileSync(new URL('./report.json',import.meta.url)))
const point=l=>[l.point[0],l.point[2],levelCode(l.floor)]
function runMap(links,l,at,n,events){
 const display=new MapDisplay(weights,l.begin(),0,make(links))
 let count=0
 for(let i=0;i<n;i++){
   const ms=500*i
   const target=i<at?l.from:l.to
   const pos=point(target)
   const sensors={independent:{source:'external-position',ms,position:[...pos]},
        events:events.filter(v=>v[0]===i).map(([_,direction,height])=>({direction,height}))}
   const s=display.step({station:l.id,ms,sensorMs:ms,base:pos,delta:[0,0],
       reference:pos[2],grid:i%2?null:{tick:i,candidates:[]},sensors})
   if(s.transition){
     assert(i>=at+1 && s.status==='mapped' && !s.fieldVerified && s.transition==='elevator'
             && s.floor===l.to.floor && s.paid===l.paid && gap(s.point,l.to.point)<=.3)
     count++
   }
 }
 assert(count<=1)
 return count
}

const policies=['baseline','retain','guarded']
const outcomes={}
for(policy of policies)outcomes[policy]=replay()
const map={}
for(policy of policies)map[policy]={pressure:0,inertial:0,expired:0,mixed:0}
const idx={'1':0,'-1':0}
const pools={'1':lifts.filter(r=>r.direction===1),'-1':lifts.filter(r=>r.direction===-1)}
const app=await loadApp(process.argv[2])
const hashes={}
try{
 for(const st of app.locations){
   const world=st.key.startsWith('l1-')?await extended(app,st):primary(app,st)
   assert.equal(world.row.digest,prev.stats[st.id].map,'A new map requires its own comparison')
   const {links,dispose}=await catalog(app,st,world)
   hashes[st.id]=links.length
   try{
     for(const l of links){
       const d=Math.sign(l.to.point[1]-l.from.point[1])
       const row=pools[d][idx[d]++%pools[d].length]
       for(policy of policies){
         const r=map[policy]
         r.pressure+=runMap(links,l,2,10,[[3,d,d*2]])
         r.inertial+=runMap(links,l,2,10,[[6,d,null]])
         r.expired+=runMap(links,l,2,10,[[7,d,null]])
         r.mixed+=runMap(links,l,Math.max(2,row.ticks-4),row.ticks,row.events)
       }
     }
   }finally{dispose()}
 }
}finally{await app.close()}
assert(idx[1]===up&&idx[-1]===down)
console.log(JSON.stringify({outcomes,map,perStation:hashes}))
