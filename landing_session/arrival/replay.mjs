import assert from 'node:assert/strict'
import {stimulus,assess} from '../velocity/station.mjs'
import {experiment,stations,prior,old,arms} from './harness.mjs'
const profiles=[...old.profiles,'extraSlow']
const [report,save]=experiment('replay')
function signal(link,name){
  if(name!=='extraSlow')return stimulus(link,name)
  const a=link.from.point
  const point=link.to.point.map((x,i)=>i===1?x:a[i]+1.6*(x-a[i]))
  return stimulus({from:link.from,to:{point}},'slow')
}
function score(group,profile,arm,a,b,output,otherLink){
  const table=group[profile]??={}
  const row=table[arm]??={n:0,hit:0,three:0,lost:0,gained:0,lost3:0,early:0,wrong:0,rescued:0,carried:0,blockedTail:0}
  row.n++
  row.otherLink=(row.otherLink??0)+Number(otherLink)
  for(const key of ['hit','three','early','wrong'])row[key]+=Number(b[key])
  row.lost+=Number(a.hit&&!b.hit)
  row.gained+=Number(!a.hit&&b.hit)
  row.lost3+=Number(a.three&&!b.three)
  for(const o of output)if(o.recoveredEnd){
    row.rescued++
    if(o.carryM>.001)row.carried++
    if(!o.restored)row.blockedTail++
  }
}
await stations((key,cfg,links,run)=>{
  const station=report.stations[key]={}
  for(const link of links){
    for(const profile of profiles){
      const input=signal(link,profile),runs=run(link.from,input)
      const results=Object.fromEntries(arms.map(arm=>[arm,assess(link,profile==='extraSlow'?'slow':profile,input,runs[arm])]))
      for(const arm of arms){
        const a=results[['both','plus'].includes(arm)?'slope':'base']
        for(const target of [station,report.total])score(target,profile,arm,a,results[arm],runs[arm].output,runs[arm].diag.transitions.some(x=>x!==link))
      }
    }
  }
  for(const profile of profiles){
    const before=prior.bounded.stations[key][profile],m=station[profile]
    assert.equal(m.base.hit,before.before)
    assert.equal(m.slope.hit,before.after)
    assert.equal(m.base.n,before.n)
  }
  console.log(key,arms.map(a=>[a,station.extraSlow[a].hit]))
})
save()
for(const [k,v] of Object.entries(report.total))console.log(k,arms.map(a=>[a,v[a].hit,v[a].wrong,v[a].early,v[a].lost]))
