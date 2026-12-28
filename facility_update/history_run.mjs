import {writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import assert from 'node:assert/strict'
import {fileURLToPath} from 'node:url'
import {home,read,sources,files,sha,open} from './prepare.mjs'
import {stations} from './stations.mjs'
import {strictPC,strictMobile} from './strict_probe.mjs'
import {extended} from './maps/pc.mjs'
import {scenes} from './scenes.mjs'
import {chains} from './chain_scenes.mjs'
import {add} from './measure.mjs'
import {crossing,inject} from './challenge.mjs'
import {scoreCase} from './history_measure.mjs'
const pc=process.argv.includes('--pc')
const original=pc?'recovery-pc.json':'recovery-mobile.json'
const frozen=read(original)
const file=original.replace('recovery','history')
const pins=()=>sources([...files,'measure.mjs','guarded.mjs','model.mjs','pc_surface.mjs',
 'maps/pc.mjs','calibration.json','strict_probe.mjs','chain_scenes.mjs','recovery.mjs',
 'history.mjs','HISTORY.md','history_run.mjs','history_measure.mjs','RECOVERY.md','challenge.mjs','challenge_run.mjs','noise.py'])
const report={source:pins(),synthetic:true,fieldVerified:false,screen:false,
 stations:{},total:{},conditions:{},trials:0}
const prior=read('calibration.json').prior
const noise=JSON.parse(execFileSync('python',['-B','-m','facility_update.noise'],{encoding:'utf8',cwd:home('../')}))
assert.equal(noise.length,2)
report.residuals=sha(JSON.stringify(noise))
function visit(map,probe,sequences){
  const table=report.stations[map.station]={links:map.links.length,unverified:map.links.filter(l=>!l.eligible).length,
     unconfirmedGate:0,unavailable:0,noWalkOut:0,chains:0,cases:0,stats:{}}
  function test(s,k,profiles){
    for(const p of profiles){
      const data=inject(s,p,noise)
      if(!data){table.noWalkOut++;continue}
      const values=scoreCase(map,prior,probe,data.s,data.observations)
      for(const [arm,m] of Object.entries(values)){
        assert.equal(m.hit5,values.raw.hit5+m.fixed-m.lost)
        add(report.total,k+'/'+arm,m)
        add(report.conditions,k+'/'+p+'/'+arm,m)
        add(table.stats,(s.links.length===2?'chain':s.negative?'negative':'single')+'/'+arm,
          {cases:1,end3:m.end3,end5:m.end5,endFloor:m.endFloor,...(arm==='raw'?{}:{ok:m.ok,wrong:m.wrong,endJoint:m.endJoint})})
      }
      table.cases++;report.trials++
    }
  }
  for(const z of sequences){
    if(!z.link.eligible)continue
    if(z.excluded){table.unavailable++;continue}
    const s=crossing(z,probe)
    if(!s){table.unconfirmedGate++;continue}
    if(s.negative)test(s,s.category,['clean','right','outage'])
    else if(s.link.kind==='gate')test(s,'gate',['clean','right','long','short','outage'])
    else test(s,s.category,['cabin','shortGap','moving','height','outage'])
  }
  for(const s of chains(map,probe)){
    const [a,b]=s.links
    table.chains++
    const kind=b.physicalId===a.physicalId?'back':b.kind
    test(s,'to-'+kind,['cabin','long','shortGap','dev0','dev1'])
  }
}
if(pc){
  const root=fileURLToPath(home('../../station-guide/'))
  for await(const item of extended(root,null,(app,grid,map)=>{
    const probe=strictPC(app,grid,map)
    visit(map,probe,scenes(map,probe))
  }))assert(report.stations[item.station])
}else{
  await stations((map,probe,cfg)=>{
    const q=open(map.key)
    assert.deepEqual(q.map,map)
    visit(map,strictMobile(cfg,map),q.data)
  })
}
assert.equal(Object.keys(report.stations).length,pc?102:3)
assert.equal(frozen.trials,report.trials)
assert.equal(frozen.residuals,report.residuals)
for(const [k,m] of Object.entries(report.conditions))if(!k.endsWith('/history'))assert.deepEqual(m,frozen.conditions[k])
console.log('synthetic',report.trials)
for(const [k,v] of Object.entries(report.total))
 if(k.endsWith('/history'))console.log(k,v.cases,v.ok,v.wrong,v.end5,v.endJoint,v.hit5,v.points,v.rejoinError)
assert.deepEqual(pins(),report.source)
if(process.argv.includes('--save'))writeFileSync(home(file),JSON.stringify(report)+'\n',{flag:'wx'})
else assert.deepEqual(report,read(file))
