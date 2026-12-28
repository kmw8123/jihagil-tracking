import assert from 'node:assert/strict'
import {fileURLToPath} from 'node:url'
import {existsSync,readFileSync,writeFileSync} from 'node:fs'
import {extended} from '../maps/pc.mjs'
import {duplicate} from './controls.mjs'
import {cached} from './cache.mjs'
import {build} from './model.mjs'
import {play,normalPlans} from './physical.mjs'
import {agree} from './run.mjs'

// The prior count changed. Retain the group as a prospective check rather
// than claiming that the current menus are the same historical records.
const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
if(process.argv.includes('--separate')){
  const groups=JSON.parse(readFileSync(new URL('../../blocked_motion/audit.json',import.meta.url))).stations
  const prior=groups.find(h=>h.id==='st-0150').origins.filter(t=>t.checks.menus===10)
  assert.equal(prior.length,1)
  const [h]=prior
  for await(const _ of extended(root,'st-0150',async(app,g,row)=>{
    const c=build(app,g,row),api=await app.load('domain/physicalWalk'),surf=cached(g)
    const nodes=new Map()
    for(const item of await app.loadWalkRoutes(row.station)){
      const b=item.boarding
      if(!b)continue
      const i=g.nearest(g.data.routes[item.id].start)
      if(!nodes.has(i))nodes.set(i,[])
      nodes.get(i).push(item)
    }
    const match=[...nodes].filter(([i,items])=>g.floor(i)===h.floor&&
      agree([...new Set(items.map(t=>t.boarding.startLabel??t.boarding.exit))].sort(),h.labels.slice().sort())&&duplicate(g,i,h))
    assert.equal(match.length,1)
    const [start,items]=match[0]
    const targets=items.map(q=>g.nearest(g.data.routes[q.id].target))
    const plans=normalPlans(c,[start],targets)
    const report={simulation:true,historicalMenus:h.checks.menus,matchedAsHistorical:false,
      current:items.length,normal:{total:0,arrived:0,enhanced:0},elevator:{total:0,arrived:0,enhanced:0}}
    for(const q of items){
      const b=q.boarding,s=g.data.routes[q.id],m=report[b.mode]
      assert.ok(!app.exitClosures.some(t=>t.station===row.station&&t.exit===b.exit))
      const n=new api.StationNavigator(surf,s)
      const w=play(c,n,b.mode,n.routeFrom(n.begin,30000),api)
      m.total++
      if(!w.arrived)continue
      m.arrived++
      if(b.mode==='normal'){
        assert.equal(w.ride,0)
        if(plans(n,api,c.initial).arrived||plans(n,api,c.expanded).arrived)m.enhanced++
      }else if(w.failure.size===0)m.enhanced++
    }
    const dest=new URL('changed.json',import.meta.url)
    if(existsSync(dest))assert.deepEqual(JSON.parse(readFileSync(dest)),report)
    else writeFileSync(dest,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
    console.log(JSON.stringify(report))
  })){}
}
