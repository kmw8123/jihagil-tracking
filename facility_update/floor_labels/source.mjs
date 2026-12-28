// Independent static material view. No app itineraries, planned routes, test
// walks or inferred landings are inputs to these certificates.
import {readFileSync,openSync,readSync,closeSync} from 'node:fs'
import {join} from 'node:path'
import {strictPC} from '../strict_probe.mjs'
import {distance} from '../surface.mjs'

const read=p=>JSON.parse(readFileSync(p))
const exact=(p,q)=>distance(p,q)<1e-5 && Math.abs(p[1]-q[1])<1e-5
const level=(g,i)=>g.floor(i)
const support=(g,q)=>{
  const i=g.nearest(q.point,.34)
  return i>=0 && level(g,i)===q.floor && distance(g.xyz(i),q.point)<=g.pitch*.75 &&
    Math.abs(g.xyz(i)[1]-q.point[1])<.001
}

// Validate the local stair material against the independent pre-export
// cross-sections and the actual horizontal triangles of the same mesh.
function treads(grid,raw,record,path) {
  if (!record || record.sha256!==grid.data.sha) return null
  const sections=record.stairs.filter(s=>s.source===raw.source.url &&
    grid.data.stairs.some(t=>exact(t.a,s.a)&&exact(t.b,s.b)))
  if (!sections.length) return null
  const planes=new Map()
  const fd=openSync(path,'r')
  function decode(info,T){
    const bytes=new Uint8Array(info.byteLength)
    if(readSync(fd,bytes,0,bytes.length,info.byteOffset)!==bytes.length)throw Error('Missing primitive')
    return new T(bytes.buffer)
  }
  try {
    for (const id of new Set(sections.map(s=>s.primitive))) {
      const obj=raw.primitives.find(q=>q.id===id)
      if(!obj)continue
      const pos=decode(obj.positions,Float32Array), ix=decode(obj.indices,Uint32Array)
      const planesAt=new Set(sections.filter(s=>s.primitive===id).flatMap(s=>s.points.map(p=>Math.round(p[1]*1000))))
      for(let j=0;j<ix.length;j+=3){
        const a=ix[j]*3,b=ix[j+1]*3,c=ix[j+2]*3
        const y=pos[a+1]
        if(Math.abs(y-pos[b+1])>.001 || Math.abs(y-pos[c+1])>.001)continue
        const mm=Math.round(y*1000)
        if(!planesAt.has(mm))continue
        const x=pos[a],z=pos[a+2],u=pos[b]-x,v=pos[b+2]-z,r=pos[c]-x,s=pos[c+2]-z
        const det=u*s-v*r
        if(Math.abs(det)<1e-9)continue
        const list=planes.get(mm)??[]
        list.push((px,pz)=>{
          const dx=px-x,dz=pz-z
          const k=(dx*s-dz*r)/det,l=(dz*u-dx*v)/det
          return k>=-1e-5 && l>=-1e-5 && k+l<=1.00001
        })
        planes.set(mm,list)
      }
    }
  }finally{closeSync(fd)}
  const check=i=>{
    const [x,y,z]=grid.xyz(i)
    return planes.get(Math.round(y*1000))?.some(hit=>hit(x,z))===true
  }
  // A pause can occur on any tread or on a switchback. A shared height
  // between the upper and lower sections is not evidence of a destination.
  check.terminal=(y,sign)=>{
    const end=s=>sign>0?s.b:s.a
    const start=s=>sign>0?s.a:s.b
    return sections.some(s=>Math.abs(end(s)[1]-y)<=.30 && !sections.some(t=>
      t.primitive===s.primitive && Math.abs(start(t)[1]-end(s)[1])<=.001))
  }
  return check
}

// Fare doors between two naming schemes may have identical elevations.
// A certificate is local to a single bank, never a station-wide floor alias.
function aliases(grid,map,raw,facilities) {
  const out=[]
  const material=id=>raw.primitives.find(p=>p.id===id)
  for(const g of map.links){
    if(g.kind!=='gate'||g.why!=='floor-conflict'||!g.crossingProbe||g.from.paid===g.to.paid)continue
    const b=grid.data.gates[g.bankIndex]
    const entry=g.from.paid?g.to:g.from, paid=g.from.paid?g.from:g.to
    if(!b || material(b.body)?.materialName!=='SBgate01' ||
        material(b.body).nodeName!==b.floor || material(b.support)?.nodeName!==b.floor ||
        paid.floor!==b.floor || !support(grid,entry) || !support(grid,paid) ||
        entry.point[1]!==paid.point[1] || entry.point[1]!==b.lane[1])continue
    if(!facilities.some(f=>f.gubun==='EV'&&f.dtlLoc.includes(b.id+'번출입구')&&
       f.dtlLoc.includes(entry.floor)&&f.dtlLoc.includes(paid.floor)))continue
    const lifts=map.links.filter(l=>l.kind==='elevator'&&l.eligible&&l.directionKnown&&
      l.to.floor===entry.floor&&l.to.paid===entry.paid&&l.to.point[1]===entry.point[1])
    if(lifts.length!==1)continue
    // The continuous fare plane and rounded grid transition must coincide
    // to within one cell. They need not occupy the same 4 cm substep.
    const begin=grid.nearest(g.from.point), end=grid.nearest(g.to.point)
    let w={point:g.from.point.slice(),i:begin,paid:g.from.paid?g.bankIndex:-1,arrived:false}
    const charges=[],labels=[]
    let ok=true
    for(let k=Math.ceil(distance(w.point,g.to.point)/.04);k>0;k--){
      const dx=(g.to.point[0]-w.point[0])/k,dz=(g.to.point[2]-w.point[2])/k
      const q=grid.walk(w,dx,dz,Math.hypot(dx,dz))
      const change=(w.paid>=0)!==(q.paid>=0)
      if(change)charges.push(q.point)
      if(grid.floor(q.i)!==grid.floor(w.i))labels.push(q.point)
      if(q.transferred||q.point[1]!==b.lane[1])ok=false
      w=q
    }
    if(ok&&charges.length===1&&labels.length===1&&distance(charges[0],labels[0])<=grid.pitch&&
        w.i===end&&w.paid===(g.to.paid?g.bankIndex:-1))
      out.push({...g,eligible:true,why:'same-elevation-fare-label',labelOnly:true,adjacentLift:lifts[0]})
  }
  return out
}

// The public station labels for these sources are the raw cell labels.
// No changes to the app, its grid, or the original facility inventory.
export function materials(root,grid,map) {
  if(!map.pinned||!map.scene||grid.data.station!==map.station)throw Error('Unpinned grid')
  const dir=join(root,'research/line1'), model=join(dir,'smap',map.station)
  const raw=read(join(model,'decoded-geometry.json'))
  if(raw.source.sha256!==grid.data.sha)throw Error('Source mismatch')
  const facilities=read(join(dir,'official-plans/source',map.station+'-facilities.json')).resultStinCnvInfoList
  const anchor=read(join(dir,'physical/north/anchors.json'))[map.station]
  const tread=treads(grid,raw,anchor,join(model,'decoded-geometry.bin'))
  const local=aliases(grid,map,raw,facilities)
  const app={stationFloorLabel:(_,f)=>f}
  const regular=strictPC(app,grid,map)
  function crossing(w,q,arrival) {
    const a=grid.floor(w.i),b=grid.floor(q.i),paid=w.paid>=0
    let probe=regular, pool=map.links
    if(a!==b){
      if(w.point[1]!==q.point[1])return null
      pool=local.filter(g=>g.from.floor===a&&g.to.floor===b&&g.from.paid===paid &&
        g.from.point[1]===w.point[1] && (paid||g.adjacentLift===arrival))
      if(pool.length!==1)return null
      // Temporary label equivalence only at this bank and only for this step.
      // Geometry, signed aperture, direction, fare and raw occupancy are intact.
      const projected={...pool[0],to:{...pool[0].to,floor:a}}
      probe=strictPC({stationFloorLabel:(_,f,y)=>f===b&&y===w.point[1]?a:f},grid,{links:[projected]})
    }
    const test=probe({point:w.point,floor:a,paid},[q.point])
    if(test?.hits.length!==1||!test.hits[0].bankId||test.paid!==(q.paid>=0))return null
    const found=pool.filter(g=>g.kind==='gate'&&g.eligible&&g.directionKnown&&
      g.from.floor===a&&g.to.floor===b&&g.from.paid===paid&&g.to.paid===test.paid&&
      g.bankId===test.hits[0].bankId)
    return found.length===1?found[0]:null
  }
  return {tread,local,crossing}
}
