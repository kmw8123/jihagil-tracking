// Follow only the first next cell and request a new section on every step.
// This differs from advancing along a cached path or a single detour.
import {source,layers,hash,json} from '../station_system/source.mjs'
import {version} from '../floor_sync/windows.mjs'
import {readFileSync,writeFileSync,existsSync,mkdirSync} from 'node:fs'
import {resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
const file=f=>fileURLToPath(new URL(f,import.meta.url))
const edges=json(file('../sample_recovery/edges.json'))
const stamp=hash(readFileSync(file('rolling.mjs'),'utf8').replaceAll('\r\n','\n'))
export function roll(nav,offset){
 const m=nav.surface,seen=new Map(),records=[]
 let w=nav.begin,paid=0,rides=0,frames=0,steps=0
 const exit=(state,detail={})=>({state,steps,paid,rides,frames,...detail})
 const gate=m.data.gates[nav.bank]
 if(!gate)return exit('noBank')
 for(;steps<30000&&!w.arrived;steps++){
   const key=[w.i,w.paid,!!w.transferred,w.via??0,!!w.rode,!!w.bridged,!!w.entered,w.publicRides??0,w.paidRides??0].join('/')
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

export const tally=rows=>{
 const out={menus:0,normal:0,elevator:0,arrived:0,failed:0,steps:0,rides:0,frames:0}
 for(const r of rows){
  out.menus++;out[r.mode]++;out.steps+=r.steps;out.rides+=r.rides;out.frames+=r.frames
  if(r.state!=='arrived')out.failed++
  out[r.state]=(out[r.state]??0)+1
 }
 return out
}
if(resolve(process.argv[1])===fileURLToPath(import.meta.url)){
 const app=await source(process.argv[2])
 const root=app.path('artifacts/line1/dec25/rolling-01')
 mkdirSync(root,{recursive:true})
 const report={engine:version(app),code:stamp,stations:{},total:{}}
 try{
  const {StationNavigator,offset}=await app.load('domain/physicalWalk')
  assert.equal(report.engine,edges.engine)
  const all=[]
  for(const st of app.locations.filter(s=>s.key.startsWith('l1-'))){
    const {digest,map}=layers(app,st)
    assert.equal(digest,edges.rows.find(r=>r.id===st.id).digest)
    const routes=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding)
    const current=resolve(root,st.id+'.json')
    const cached=existsSync(current)&&process.argv.includes('--resume')?json(current):null
    let rows=[]
    if(cached){
      assert.equal(cached.digest,digest);assert.equal(cached.code,stamp)
      assert.deepEqual(routes.map(r=>r.id),cached.rows.map(r=>r.id))
      rows=cached.rows
    }else{
      for(const r of routes){
        const n=new StationNavigator(map,map.data.routes[r.id])
        const mode=r.boarding.mode
        assert(['normal','elevator'].includes(mode))
        assert.equal(!!n.stepFree,mode==='elevator')
        rows.push({id:r.id,mode,...roll(n,offset)})
      }
      const record={digest,code:stamp,rows}
      if(!existsSync(current)&&process.argv.includes('--write'))writeFileSync(current,JSON.stringify(record),{flag:'wx'})
      else assert.deepEqual(json(current),record)
    }
    all.push(...rows)
    const v=tally(rows)
    report.stations[st.id]=v
    if(v.failed||Object.keys(report.stations).length%20===0)console.log(st.id,all.length,v.failed)
  }
  report.total=tally(all)
  console.log(report.total)
  assert.equal(report.total.normal,1987);assert.equal(report.total.elevator,1671)
  const target=file('rolling.json')
  if(!existsSync(target)&&process.argv.includes('--write'))writeFileSync(target,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
  else assert.deepEqual(json(target),report)
 }finally{await app.close()}
}
