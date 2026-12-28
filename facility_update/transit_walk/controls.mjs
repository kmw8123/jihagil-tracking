// Diagnose only. No approximate correspondence is credited in the main run.
import {source,layers} from '../../station_system/source.mjs'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import {agree} from './run.mjs'

const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const file=p=>JSON.parse(readFileSync(new URL(p,import.meta.url)))
export const duplicate=(g,i,record)=>{
  const table={'+X':[1,0],'-X':[-1,0],'+Z':[0,1],'-Z':[0,-1]}
  return record.sides.every(s=>{
    const [x,z]=table[s.direction],point=g.xyz(i)
    const p=g.walk({i,point,paid:-1,arrived:false},x,z,.5)
    return (g.step(i,x,z)>=0)===s.canStep&&Math.round(1000*Math.hypot(point[0]-p.point[0],point[2]-p.point[2]))===s.directMm
  })
}
if(process.argv.includes('--controls')){
  const app=await source(root)
  const z={attempts:0,starts:0,matched:0,labels:0,floors:0,menus:0,noLabel:0,noFloor:0,
    changedCount:0,changedMovement:0,ambiguous:0,withSameGeometry:0,heldPriorMenus:0,currentSameStart:0}
  try{
    for(const h of file('../../blocked_motion/audit.json').stations){
      const st=app.locations.find(s=>s.id===h.id)
      const {map:g,digest}=layers(app,st)
      assert.equal(digest,file('../../station_system/coverage.json').stations[st.id].digest)
      const menu=await app.loadWalkRoutes(st.id),nodes=new Map()
      for(const {id,boarding:b} of menu){
        if(!b)continue
        const i=g.nearest(g.data.routes[id].start)
        if(!nodes.has(i))nodes.set(i,{i,labels:new Set(),n:0})
        const a=nodes.get(i)
        a.labels.add(b.startLabel??b.exit)
        a.n++
      }
      for(const t of h.origins){
        z.attempts+=t.attempts.length
        z.starts++
        const label=[...nodes.values()].filter(m=>agree([...m.labels].sort(),t.labels.slice().sort()))
        const floor=label.filter(m=>g.floor(m.i)===t.floor)
        const size=floor.filter(m=>m.n===t.checks.menus)
        const same=size.filter(m=>duplicate(g,m.i,t))
        if(label.length)z.labels++
        if(floor.length)z.floors++
        if(size.length)z.menus++
        if(same.length===1){z.matched++;continue}
        z.heldPriorMenus+=t.checks.menus
        const others=floor.filter(m=>duplicate(g,m.i,t))
        if(others.length===1){z.withSameGeometry++;z.currentSameStart+=others[0].n}
        if(!label.length)z.noLabel++
        else if(!floor.length)z.noFloor++
        else if(!size.length)z.changedCount++
        else if(!same.length)z.changedMovement++
        else z.ambiguous++
      }
    }
  }finally{await app.close()}
  console.log(JSON.stringify(z))
  const dest=new URL('controls.json',import.meta.url)
  if(existsSync(dest))assert.deepEqual(file('controls.json'),z)
  else writeFileSync(dest,JSON.stringify(z,null,2)+'\n',{flag:'wx'})
}
