import {experiment,stations} from './harness.mjs'
import {scene,evaluate,names} from './scenes.mjs'
const [report,save]=experiment('extension',['EXTENSION.md','scenes.mjs'])
function add(row,values){
  for(const [k,v] of Object.entries(values))row[k]=(row[k]??0)+v
}
await stations((key,cfg,links,run)=>{
  const station=report.stations[key]={}
  for(const link of links)for(const name of names){
    const s=scene(cfg,link,name)
    const pair=s.excluded?null:run(s.start,s.input,['base','end','late','plus','confirm'])
    for(const group of [station,report.total]){
      const q=group[name]??={all:0,approach:0,exit:0,base:{},end:{},lost:0,gained:0,lost3:0}
      q.all++
      if(s.excluded){q[s.excluded]++;continue}
      const a=evaluate(s,pair.base.output),b=evaluate(s,pair.end.output)
      add(q.base,a);add(q.end,b)
      for(const k of ['late','plus','confirm']){
        const m=evaluate(s,pair[k].output)
        add(q[k]??={},{...m,lost:Number(a.hit&&!m.hit),gained:Number(!a.hit&&m.hit),
          lost3:Number(a.three&&!m.three),otherLink:Number(pair[k].diag.transitions.some(x=>x!==link))})
      }
      q.lost+=Number(a.hit&&!b.hit)
      q.gained+=Number(!a.hit&&b.hit)
      q.lost3+=Number(a.three&&!b.three)
    }
  }
  console.log(key,names.map(n=>[n,station[n].base.n,station[n].base.hit,station[n].late?.hit,station[n].late?.wrong,station[n].confirm?.hit,station[n].confirm?.wrong,station[n].confirm?.early]))
})
save()
