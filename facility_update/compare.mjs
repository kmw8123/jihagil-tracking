import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {home,read,sources,files,open} from './prepare.mjs'
import {fileURLToPath} from 'node:url'
import {stations} from './stations.mjs'
import {pcProbe} from './pc_surface.mjs'
import {profiles,scenes} from './scenes.mjs'
import {extended} from './maps/pc.mjs'
import {evaluate,add} from './measure.mjs'

const pc=process.argv.includes('--pc')
const runfile=pc?'pc.json':'comparison.json'
const pins=()=>sources([...files,'measure.mjs','guarded.mjs','model.mjs','pc_surface.mjs','compare.mjs','FOLLOW.md','audit.json','maps/pc.mjs','calibration.json'])
const report={source:pins(),fieldVerified:false,synthetic:true,screen:false,stations:{},total:{},conditions:{},trials:0}
const previous=read('audit.json')
let visits=0
function visit(map,probe,data){
  const key=map.station
  const table=report.stations[key]={flagged:map.links.filter(l=>!l.eligible).length,records:map.links.length,
    excludedRecords:map.excluded.length,totals:{},missing:{},unconfirmed:{}}
  for(const s of data){
    if(s.excluded){add(table.missing,s.category,{[s.excluded]:1});continue}
    if(!s.link.eligible&&pc){add(table.unconfirmed,s.category,{records:1});continue}
    const k=s.category
    for(const profile of Object.keys(profiles)){
      if(['gate','approachBack','parallel'].includes(k)&&profile==='flatPressure')continue
      const result=evaluate(map,s,profile,probe)
      report.trials++
      add(table.totals,k,result)
      add(report.total,k,result)
      add(report.conditions,k+'/'+profile,result)
    }
  }
  if(++visits%10===0||!pc)console.log(visits,key,report.trials)
}
if(pc){
  const root=fileURLToPath(home('../../station-guide/'))
  for await(const item of extended(root,null,(app,grid,map)=>{
    const probe=pcProbe(app,grid)
    visit(map,probe,scenes(map,probe))
  }))assert(report.stations[item.station])
}else{
  await stations((map,probe)=>{
    const q=open(map.key)
    assert.deepEqual(q.map,map)
    visit(map,probe,q.data)
  })
}
assert.equal(visits,pc?102:3)
for(const [k,t] of Object.entries(report.total)){
  assert.equal(t.corrected5+t.xyError+t.pending+t.floorError,t.n)
  assert.equal(t.control5+t.fixed-t.lost,t.corrected5)
  console.log(k,t.cases,t.correct,t.wrong,t.control5,t.corrected5,t.n,t.rejoined,t.rejoinWrong)
}
if(!pc)for(const [k,v] of Object.entries(report.conditions)){
  const a=previous.byCondition[k]
  for(const f of ['raw5','n','cases','eligible','rawCm'])assert.equal(v[f],a[f])
}
assert.deepEqual(pins(),report.source)
if(process.argv.includes('--save'))writeFileSync(home(runfile),JSON.stringify(report)+'\n',{flag:'wx'})
else assert.deepEqual(report,read(runfile))
