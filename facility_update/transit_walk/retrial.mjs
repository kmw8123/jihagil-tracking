import assert from 'node:assert/strict'
import {existsSync,readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {extended} from '../maps/pc.mjs'
import {build} from './model.mjs'
import {reserved} from './reserve.mjs'
import {cached} from './cache.mjs'
import {supplemental} from './extension.mjs'
import {play,normalPlans,modeAllowed} from './physical.mjs'

const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const add=(z,k)=>z[k]=(z[k]??0)+1
const checkRoute=(o,p)=>{
  if(p.arrived||p.pre)add(o,'beforeGate')
  if(p.arrived||p.post)add(o,'afterGate')
  if(!p.arrived){add(o,'held'+p.reason);return}
  add(o,'arrived')
  if(p.pre.length&&p.post.length)add(o,'bothFlights')
  if([...p.pre,...p.post].some(t=>t.conditional))add(o,'extended')
}
if(process.argv.includes('--sinseol')){
  for await(const _ of extended(root,'st-0156',async(app,g,row)=>{
    const ctx=build(app,g,row)
    const {graph,passed,held}=supplemental(ctx,row)
    const current={...ctx,expanded:graph}
    const list=(await app.loadWalkRoutes(row.station)).filter(r=>r.boarding?.mode==='normal'&&
      !app.exitClosures.some(c=>c.station===row.station&&c.exit===r.boarding.exit))
    const surface=cached(g),api=await app.load('domain/physicalWalk')
    const routes=list.map(t=>g.data.routes[t.id])
    const starts=new Set(routes.map(r=>g.nearest(r.start))),goals=new Set(routes.map(r=>g.nearest(r.target)))
    const plan=normalPlans(ctx,starts,goals),enhanced=normalPlans(current,starts,goals)
    const report={simulated:true,fieldVerified:false,routeAuthorization:false,passed,held,total:routes.length,
      initial:{},apron:{},extension:{},reserved:{},line:{},baselineReplay:0,normalLifts:0}
    for(const [k,r] of routes.entries()){
      assert.ok(modeAllowed(r,'normal'))
      const nav=new api.StationNavigator(surface,r)
      const path=nav.routeFrom(nav.begin,30000)
      const original=play(ctx,nav,'normal',path,api)
      assert.ok(original.arrived&&original.gateOK&&!original.ride)
      report.baselineReplay++
      const first=plan(nav,api,ctx.initial)
      const apron=first.arrived?first:plan(nav,api,ctx.expanded)
      const improved=apron.arrived?apron:enhanced(nav,api,current.expanded)
      checkRoute(report.initial,first)
      checkRoute(report.apron,apron)
      checkRoute(report.extension,improved)
      const completed=improved.reason==='overlap'?reserved(current,graph,nav,api):improved
      checkRoute(report.reserved,completed)
      const by=report.line[list[k].boarding.line]??={}
      add(by,'total')
      checkRoute(by,completed)
    }
    console.log(JSON.stringify(report))
    const loc=new URL('reserved.json',import.meta.url)
    if(existsSync(loc))assert.deepEqual(JSON.parse(readFileSync(loc)),report)
    else writeFileSync(loc,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
  })){}
}
