// The app's registered PC grid is the only coordinate source.  No requested path.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {source,layers} from '../../station_system/source.mjs'
import {levelCode} from '../../station_system/tracking.mjs'
import {catalog} from '../../lift_link/catalog.mjs'
import {axis,endpoint,gatePair,horizontal,link,station,xyz} from './shared.mjs'
import {mobileIds} from './mobile.mjs'

const report=JSON.parse(readFileSync(new URL('../../station_system/coverage.json',import.meta.url)))
function floor(app,map,i){
  if(i<0)return null
  const p=map.xyz(i)
  return app.stationFloorLabel(map.data.station,map.floor(i),p[1],p[2])
}
function side(app,map,i,paid){
  return endpoint(map.xyz(i),floor(app,map,i),paid,null)
}
function mouth(map,b,delta){
  return map.nearest([b.lane[0]+delta*b.normal[0],b.lane[1],b.lane[2]+delta*b.normal[1]],.34)
}

// Connectivity alone does not label a fare zone. Start at measured canonical
// gate approaches only and retain conflicts as unknown. Never use a destination.
export function zones(map,seeds){
  const values=new Uint8Array(map.data.count)
  const queue=new Int32Array(map.data.count)
  const {links,fare}=map
  for(const [i,value] of seeds){
    const bit=value?2:1
    if(values[i]&bit)continue
    let first=0,last=0
    queue[last++]=i;values[i]|=bit
    while(first<last){
      const a=queue[first++]
      for(let k=0;k<4;k++){
        const j=links[4*a+k]
        if(j<0||values[j]&bit||fare[4*a+k]||fare[4*j+(k^1)]||links[4*j+(k^1)]!==a)continue
        values[j]|=bit
        queue[last++]=j
      }
    }
  }
  return i=>values[i]===1?false:values[i]===2?true:null
}
function gates(app,map,excluded){
  const seeds=[],rows=[]
  for(const [index,b] of map.data.gates.entries()){
    const id='gate-'+index
    const i=mouth(map,b,-.9),j=mouth(map,b,.9)
    if(i<0||j<0){excluded.push({id,kind:'gate',reason:'missing-model-mouth'});continue}
    const a=side(app,map,i,false),c=side(app,map,j,true)
    const meta={id,physicalId:id,bankId:id,bankIndex:index,sourceId:b.id??null,
      center:b.lane.slice(),normal:b.normal.slice(),width:b.width??null,
      provenance:'app-bank-approaches',modelFloor:b.floor,
      boundary:[b.a,b.b],effectiveWidth:b.posts?null:b.width??.84}
    const links=gatePair(meta,a,c,false,(from,to)=>{
      const start=from.paid?j:i,finish=from.paid?i:j
      const w={point:map.xyz(start),i:start,paid:from.paid?index:-1,arrived:false}
      const after=map.walk(w,to.point[0]-w.point[0],to.point[2]-w.point[2],horizontal(from.point,to.point))
      return after.i===finish&&after.paid===(to.paid?index:-1)
    })
    if(links.every(l=>l.eligible))seeds.push([i,false],[j,true])
    rows.push(...links)
  }
  return {rows,seeds}
}
function flights(app,map,paid,excluded){
  const result=[]
  for(const [list,kind] of [['stairs','stairs'],['escalators','escalator']]){
    for(const [index,t] of map.data[list].entries()){
      const id=kind+'-'+index
      // An escalator object in the stair list is not evidence of two stair directions.
      if(t.kind&&t.kind!==kind){excluded.push({id,kind,sourceKind:t.kind,reason:'facility-type-conflict'});continue}
      if(!xyz(t.a)||!xyz(t.b)){excluded.push({id,kind,reason:'missing-model-ends'});continue}
      const i=map.nearest(t.a),j=map.nearest(t.b)
      const label=(i,f,p)=>i>=0?floor(app,map,i):f?app.stationFloorLabel(map.data.station,f,p[1],p[2]):null
      const a=endpoint(t.a,label(i,t.fromFloor,t.a),paid(i),null)
      const b=endpoint(t.b,label(j,t.toFloor,t.b),paid(j),null)
      const known=kind==='stairs'||['up','down'].includes(t.operation)
      const reverse=known&&kind==='escalator'&&(t.operation==='up')!==(b.point[1]>a.point[1])
      const pairs=kind==='stairs'?[[a,b,i,j],[b,a,j,i]]:reverse?[[b,a,j,i]]:[[a,b,i,j]]
      for(const [s,e,u,v] of pairs){
        const dy=e.point[1]-s.point[1],dir=axis(s.point,e.point)
        let passed=false
        if(u>=0&&v>=0&&dir){
          const origin=map.xyz(u),goal=map.xyz(v)
          const w={point:origin,i:u,paid:s.paid?0:-1,arrived:false}
          const next=map.walk(w,goal[0]-origin[0],goal[2]-origin[2],horizontal(origin,goal))
          passed=next.i===v&&next.paid===w.paid&&!next.transferred
        }
        const labelOK=i>=0&&j>=0&&(!t.fromFloor||map.floor(i)===t.fromFloor)&&(!t.toFloor||map.floor(j)===t.toFloor)
        const status=link({kind,id,physicalId:id,sourceId:t.id??null,
          from:{...s,axis:dir},to:{...e,axis:dir},width:t.width??null,
          direction:known?(dy>0?'up':'down'):'record-order',directionKnown:known,
          provenance:t.rebuilt?'app-rebuilt':t.primitive!=null?'app-mesh-primitive':'app-flight',
          modelOperation:t.operation??null,straightProbe:passed,fareBasis:'app-gate-connected-component',
          declaredFloors:[t.fromFloor??null,t.toFloor??null],sourceKind:t.kind??null},
          [!known&&'direction-unverified',!dir&&'missing-axis',
           (i<0||j<0)&&'missing-cell',!labelOK&&'model-floor-conflict',
           (!t.fromFloor||!t.toFloor)&&'declared-floor-missing',
           s.floor===e.floor&&'same-floor',!((levelCode(e.floor)-levelCode(s.floor))*dy>0)&&'height-or-floor-unresolved',
           (s.paid===null||e.paid===null)&&'unresolved-fare',s.paid!==e.paid&&'fare-conflict',
           !passed&&'straight-probe-failed'])
        result.push(status)
      }
    }
  }
  return result
}
async function lifts(app,st,world,excluded){
  const holds=liftHolds(st.id)
  const aliases=new Map(),observed=new Set()
  if(holds.length){
    for(const r of Object.values(world.doc.routes)){
      for(const q of [r.lift,r.entryLift,r.bridgeLift,...r.paidLifts??[],...r.publicLifts??[]].filter(Boolean)){
        const a=world.map.nearest(q.upper),b=world.map.nearest(q.lower)
        if(a<0||b<0)continue
        const k=[Math.min(a,b),Math.max(a,b)].join('/')
        if(!aliases.has(k))aliases.set(k,new Set())
        aliases.get(k).add(q.id)
      }
    }
  }
  const data=await catalog(app,st,world)
  try{
    for(const [reason,count] of Object.entries(data.issues))excluded.push({kind:'elevator',reason,records:count})
    const groups=new Map()
    const links=data.links.map((e,index)=>{
      const key=JSON.stringify([e.from.point,e.to.point].sort((a,b)=>a[1]-b[1]))
      if(!groups.has(key))groups.set(key,'elevator-'+groups.size)
      const from=endpoint(e.from.point,e.from.floor,e.paid,null)
      const to=endpoint(e.to.point,e.to.floor,e.paid,null)
      const a=e.from.i,b=e.to.i
      const local=aliases.get([Math.min(a,b),Math.max(a,b)].join('/'))??new Set()
      const reasons=holds.filter(h=>h.match(local,from,to)).map(h=>{
        observed.add(h.reason)
        return h.reason
      })
      return link({id:'elevator-record-'+index,physicalId:groups.get(key),kind:'elevator',from,to,width:null,
        direction:to.point[1]>from.point[1]?'up':'down',directionKnown:true,
        provenance:'app-registered-lift-pair',fareBasis:'app-service-side'},reasons)
    })
    for(const {reason} of holds)if(!observed.has(reason)){
      excluded.push({kind:'elevator',reason,notRegistered:true})
    }
    return links
  }finally{data.dispose()}
}
// Dec 28 local evidence-next/cross.json and evidence.json. Names are not inferred
// from similar height. Keep the two unpublished cases explicitly on hold.
export function liftHolds(id){
  const matches=(ids,regex)=>[...ids].some(k=>regex.test(k))
  const levels=(p,q,lo,hi)=>[p.floor,q.floor].sort().join('/')===[lo,hi].sort().join('/')
  switch(id){
    case 'st-0150':return [{reason:'seoul-entry-stroke-4014-vs-6100mm',
      match:s=>matches(s,/0104-?656/)}]
    case 'st-0412':return [{reason:'changdong-line4-number-stroke-revision',
      match:(s,a,b)=>matches(s,/^(?:st-0412-E[1-4])$|0125-?52[4567]/)||levels(a,b,'2F','3F')}]
    case 'st-0156':return [{reason:'sinseol-line2-exit9-both-under-maintenance',
      match:s=>matches(s,/0044-?516|0168-?265|(?:^|-)L2-(?:E9|exit9)/i)}]
    case 'st-0153':return [{reason:'jongno3-line5-stroke-conflict',
      match:(s,a,b)=>matches(s,/0164-?984/)||levels(a,b,'B4','B5')}]
    default:return []
  }
}
function boundaries(app,map){
  const doc=map.data
  const record=(q,kind)=>({kind,a:q.a,b:q.b,normal:q.normal,center:q.lane,
    floor:app.stationFloorLabel(doc.station,q.floor,q.lane[1],q.lane[2]),
    modelFloor:q.floor,eligible:false,operationVerified:false,fieldVerified:false})
  const records=(doc.fareReturns??[]).map(q=>record(q,'closed-fare-return'))
  if(doc.transfer)records.push({...record(doc.transfer,'conditional-transfer-gate'),
    reverseFrom:doc.transfer.reverseFrom??null,why:'requires-paid-entry-bank'})
  return records
}
export async function* extended(root,id,visit){
  const app=await source(root)
  try{
    assert.equal(app.locations.length,105)
    assert.deepEqual(app.mobile.map(s=>s.id).sort(),Object.values(mobileIds).sort())
    for(const st of app.locations){
      if(Object.values(mobileIds).includes(st.id)||(id&&st.id!==id))continue
      const world=layers(app,st)
      const {doc,map,header,digest}=world
      const pinned=report.stations[st.id]?.digest===digest,scene=doc.sha===header.sourceSha256
      const excluded=[]
      const {rows,seeds}=gates(app,map,excluded)
      const paid=zones(map,seeds)
      rows.push(...flights(app,map,paid,excluded),...await lifts(app,st,world,excluded))
      if(!pinned||!scene)for(const row of rows){
        row.eligible=false
        row.why=[row.why==='model-observation-only'?null:row.why,!pinned&&'inventory-changed',
          !scene&&'scene-source-mismatch'].filter(Boolean).join('|')
      }
      const row=station(st.id,st.key,rows,{source:app.models[st.id]?'smap-available':'app-plan',pinned,scene,
        boundaries:boundaries(app,map),excluded})
      await visit?.(app,map,row)
      yield row
    }
  }finally{await app.close()}
}
