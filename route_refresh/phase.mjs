// A repeated cell does not imply an infinite loop after adding a gate phase.
// Count brief reversals too, even if they now recover.
import {source,hash,json,layers} from '../station_system/source.mjs'
import {tally} from './rolling.mjs'
import {readFileSync,existsSync,writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {fileURLToPath,pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
const file=f=>fileURLToPath(new URL(f,import.meta.url))
const stamp=p=>hash(readFileSync(p,'utf8').replaceAll('\r\n','\n'))
export function replaySteps(nav,offset){
 const m=nav.surface,seen=new Map(),records=[]
 let w=nav.begin,paid=0,rides=0,frames=0,steps=0
 const exit=(state,detail={})=>({state,steps,paid,rides,frames,backtrack:records.filter((r,i)=>i&&r.i===Number(records[i-1].key.split('/')[0])).length,...detail})
 const gate=m.data.gates[nav.bank]
 if(!gate)return exit('noBank')
 for(;steps<30000&&!w.arrived;steps++){
   const key=[w.i,w.paid,!!w.transferred,w.via??0,!!w.rode,!!w.bridged,!!w.entered,w.publicRides??0,w.paidRides??0,w.gateRun??0].join('/')
   const [along,side]=offset(w.point,gate)
   if(seen.has(key)){
     const start=seen.get(key),loop=records.slice(start)
     const near=loop.some(r=>Math.abs(r.along)<=1.35&&Math.abs(r.side)<=1.30&&Math.abs(r.height)<.32)
     return exit(near?'gateLoop':'loop',{loop,previous:records.slice(Math.max(0,start-2),start)})
   }
   seen.set(key,steps)
   const i=nav.routeFrom(w,240)[1]
   if(i==null)return exit('empty',{key})
   records.push({key,i,along,side,height:w.point[1]-gate.lane[1]})
   const ride=nav.activeLift(w),prev=w
   if(ride&&ride.upper===w.i&&i===ride.lower){
     if(!nav.stepFree)return exit('unexpectedLift')
     w=nav.board(w)
     if(!w.ride)return exit('noBoard')
     rides++
     for(let j=0;w.ride;j++){if(j>=3000)return exit('rideLoop');w=nav.rideTick(w,1/30);frames++}
   }else{
     const [x,,z]=m.xyz(i)
     w=nav.advance(w,x-w.point[0],z-w.point[2],m.pitch)
     if(w.paid!==prev.paid){paid++;if(w.paid!==nav.bank)return exit('wrongBank')}
   }
   if(w.i!==i)return exit('blocked',{key,i})
 }
 if(!w.arrived)return exit('timeout')
 if(paid!==1)return exit('fare')
 return exit('arrived')
}


if(resolve(process.argv[1])===fileURLToPath(import.meta.url)){
 const app=await source(process.argv[2])
 try{
   const first=json(file('retry.json')),edges=json(file('../sample_recovery/edges.json'))
   const report={code:stamp(file('phase.mjs')),engine:first.engine,stations:{}}
   const root=app.path('artifacts/line1/dec25/rolling-fix')
   const path=resolve(root,'engine.ts')
   assert.equal(stamp(path),first.engine)
   const {StationSurface,StationNavigator,offset}=await import(pathToFileURL(path))
   const all=[]
   for(const [id,stats] of Object.entries(first.stations)){
     if(!stats.failed)continue
     const st=app.locations.find(s=>s.id===id)
     const {digest,map}=layers({...app,StationSurface},st)
     assert.equal(digest,edges.rows.find(s=>s.id===id).digest)
     const rows=json(resolve(root,'focus-'+id+'.json')).rows.filter(r=>r.state!=='arrived')
     assert.equal(rows.length,stats.failed)
     const observations=[]
     for(const r of rows){
       const n=new StationNavigator(map,map.data.routes[r.id])
       const a=replaySteps(n,offset)
       observations.push({mode:r.mode,...a})
       if(a.state!=='arrived')console.log(id,a.state,a.loop?.slice(0,2))
     }
     const v=tally(observations)
     v.reverse=observations.filter(r=>r.backtrack).length
     report.stations[id]=v
     all.push(...observations)
   }
   report.total=tally(all)
   assert.equal(report.total.menus,first.total.failed)
   console.log(report)
   const target=file('phase.json')
   if(!existsSync(target)&&process.argv.includes('--write'))writeFileSync(target,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
   else assert.deepEqual(report,json(target))
 }finally{await app.close()}
}
