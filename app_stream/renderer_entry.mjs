// Separate test entry point. The normal app build has no fixture or fake services.
import {openGps} from '/src/services/gpsSession'
import {exercise,sensorExercise} from '../landing_session/exercise.mjs'
import {elevatorScreens} from './door_test.mjs'
import {parsePositionLabMap} from '/src/domain/positionLab'
import {stationToGeo} from '/src/domain/stationGeo'
import {loadModelNavigator} from '/src/services/modelNavigation'
import {parseIsometricCatalog} from '/src/domain/isometricCatalog'
import {mergeStationInteractionMap,stationWalkingPassages} from '/src/domain/stationInteractionMap'
import {mergeStationDisplaySurfaces} from '/src/domain/stationDisplaySurfaces'
import {initialFareZone} from '/src/domain/stationFareZones'
import {withStationFloorClearance} from '/src/services/positionLabMovementClearance'
import {withStationSidewalks} from '/src/services/stationSidewalkMovement'
import {compileStation} from '/src/domain/interchange'
import {gangnamSurface,interchangeSurface} from '/src/services/gpsSurfaces'
import ddp from '/src/data/ddp.json'
import wangsimni from '/src/data/wangsimni.json'

const ensure=(x,k)=>{if(!x)throw Error(k)}
const get=async k=>(await fetch('./'+k)).json()
let progress='startup'
async function units(){
 const navigator=await loadModelNavigator()
 const raw=await get('position-lab-map.json')
 const base=gangnamMetadata(parsePositionLabMap(raw),raw)
 const b=await (await fetch('./models/gangnam-isometric-catalog.json')).arrayBuffer()
 const sum=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),x=>x.toString(16).padStart(2,'0')).join('')
 const original=parseIsometricCatalog(JSON.parse(new TextDecoder().decode(b)))
 const map=mergeStationInteractionMap(base,original,await get('models/gangnam-facility-access.json'),sum)
 const catalog=mergeStationDisplaySurfaces(original,await get('models/gangnam-display-surfaces.json'),sum)
 await prepareDoors(map,catalog,zoneAt)
 const blocks=Object.entries(catalog.floors).flatMap(([floor,d])=>d.objects.filter(x=>['gate','fareFence'].includes(x.type)).map(x=>({...x,floor})))
 const passages=stationWalkingPassages(catalog.gatePassages)
 const researchMovement={current:()=>withStationFloorClearance(withStationSidewalks(navigator.createSurfaceMovement(passages,blocks)),catalog,map.connectors)}
 const all=[]
 for(const n of base.nodes.filter(n=>n.kind==='exit')){
   const [x,y,z]=n.position
   const r={truth:{x,y,z,floor:n.level},fareZone:initialFareZone(n.level,n.position)}
   /*EXACT_GANGNAM*/
   all.push({compare,point,id:n.id})
 }
 for(const [code,doc] of Object.entries({ddp,wangsimni})){
   const engine=compileStation(doc)
   for(const n of doc.nodes.filter(x=>x.kind==='exit')){
     const active={pose:engine.pose(n)}
     /*EXACT_INTERCHANGE*/
     all.push({compare,point:initial.p,id:n.id})
   }
 }
 return all
}
const emit=(name,detail)=>window.dispatchEvent(new CustomEvent('station-'+name,{detail}))
async function check(){
 const records=await get('records.json')
 progress='maps'
 const places=await units()
 ensure(places.filter(p=>p.compare.key==='gangnam').every(p=>
   p.compare.links.filter(l=>l.observationOnly&&!l.routeEligible).length===4),'Unbound door metadata')
 const report={stations:3,origins:places.length,subscriptions:0,starts:0,stops:0,gps:0,
   frames:0,missing:0,missingOutside:0,restored:0,failedOpen:0,earlyEnd:0,comparisons:0,staleIgnored:0}
 let token=0
 window.StationLocation={start(k){token=k;emit('location',{token,status:'GPS 위치를 찾고 있어요'})},stop(k){ensure(k===token,'gps teardown')}}
 window.StationMotion={start(k){ensure(k===token,'start');report.starts++;emit('motion',{token,kind:'start',baro:true})},
    stop(k){ensure(k===token,'stop');report.stops++}}
 const ui=()=>document.querySelector('[data-motion-lab="1"]')
 for(const [n,{compare,point,id}] of places.entries())for(const outage of [false,true]){
   progress=compare.key+'-'+n+'-subscribe'
   const mock={station:compare.key,p:point,receive(){report.gps++;return true},tick(){},
               get plan(){throw Error('Destination in estimator')}}
   const subscription=openGps(mock,id,false,()=>{},compare)
   await Promise.resolve()
   report.subscriptions++
   ensure(ui(),'No research control')
   ui().querySelector('button').click()
   const dialog=document.querySelector('dialog[open]')
   dialog.querySelector('input').value=String(n%4*90)
   dialog.querySelector('form').requestSubmit()
   if(!ui()){report.failedOpen++;subscription.close();continue}
   const position=stationToGeo(compare.key,point[0],point[2])
   emit('location',{token,fix:{...position,accuracy:5,timestamp:1000},motionNs:100e6,receivedNs:120e6})
   const label=ui().querySelector('span')
   const before=label.textContent
   emit('motion',{token:token-1,kind:'stop'})
   ensure(ui()&&label.textContent===before,'Stale changed live token')
   report.staleIgnored++
   let restored=false
   progress=compare.key+'-'+n+'-frames'
   for(const [untilNs,src] of records[n%records.length]){
     const rows=outage?src.filter(([t])=>t<=3e9||t>5e9):src
     emit('motion',{token,kind:'batch',untilNs,rows})
     if(!ui()){report.earlyEnd++;break}
     if(untilNs%500e6!==100e6||untilNs<600e6)continue
     const ms=untilNs/1e6-100
     const text=label.textContent
     ensure(text.includes((ms/1000).toFixed(1)+'초'),'No scheduled report')
     report.frames++
     if(text.includes('GPS 차이'))report.comparisons++
     const missing=text.includes('신호 대기')
     if(outage&&ms>3000&&ms<=5000){
       ensure(missing,'Outage advanced')
       report.missing++
     }else if(missing)report.missingOutside++
     else if(outage&&ms>5000)restored=true
   }
   if(restored)report.restored++
   subscription.close()
   ensure(!ui(),'Leaked UI')
 }
 progress='transfer matrix'
 const transfers=exercise(places)
 progress='raw sensor screen'
 const save={...report}
 const screens=await sensorExercise(places,openGps,emit,ui,()=>token)
 progress='door probes'
 const doors=await elevatorScreens(places,openGps,emit,ui,()=>token)
 console.log('AUDIT_DONE '+JSON.stringify({...save,...transfers,...screens,...doors}))
}
check().catch(e=>console.log('AUDIT_ERROR '+progress+' '+String(e.message).slice(0,135)))
