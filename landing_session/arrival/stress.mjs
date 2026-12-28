import {experiment,stations} from './harness.mjs'
import {scene,distance} from './scenes.mjs'
import assert from 'node:assert/strict'
const [report,save]=experiment('stress',['scenes.mjs','STRESS.md'])
const names=['lower','higher','almost','roundtrip']
const methods=['base','plus','confirm']
const equal=(a,b)=>a.floor===b.floor&&a.paid===b.paid&&distance(a.point,b.point)<.05&&Math.abs(a.point[1]-b.point[1])<.15
const supported=l=>l.directionKnown&&!l.simulationOnly&&l.provenance!=='inferred'
function input(cfg,link,name){
  const reverse=name==='almost'||name==='roundtrip'
  const s=scene(cfg,link,reverse?'nearBack':'biased')
  const a=link.from.point,b=link.to.point,dy=b[1]-a[1]
  const duration=Math.max(200,Math.ceil(distance(a,b)*(name==='almost'?.94:1)/.6*2)*20)
  const end=160+duration,last=reverse?end+160+duration:end
  // Same waveform as the extension, except for true turn and pressure amplitude.
  const events=[]
  const scale={lower:.92,higher:1.08,almost:.94,roundtrip:1}[name]
  for(let i=1;i<=(last+200)/4;i++){
    const rows=[]
    for(let j=i*4-3;j<=4*i;j++){
      const t=j/40,ns=j*25e6,angle=reverse?Math.PI*Math.min(1,Math.max(0,(j-end-140)/20)):0
      const moving=j>160&&j<end||j>end+160&&j<last
      const z=9.81+(moving?1.6*Math.sin(2*Math.PI*t*1.6):0)
      const f=Math.max(0,Math.min(1,(j-160)/duration,reverse?(last-j)/duration:1))
      const p=1e5*Math.exp(-scale*f*dy/8434.5)
      const w=reverse&&j>end+140&&j<=end+160?-2*Math.PI:0
      for(const [id,v] of [['acc',[0,0,z]],['gyro',[0,0,w]],['rotation',[0,0,-Math.sin(angle/2),Math.cos(angle/2)]],['baro',[p]]])
        rows.push([ns,ns,id,v])
    }
    events.push({token:1,kind:'batch',untilNs:i*1e8,rows})
  }
  const heading=Math.atan2(b[2]-a[2],b[0]-a[0])
  assert(Math.abs(heading+(reverse?0:Math.PI/90)-s.input.heading)<1e-6)
  return {from:link.from,input:{events,heading},end:end*25,last:last*25}
}
function score(o,link,name,s,run,back){
  const a=o[name]??={}
  for(const k of methods){
    const q=a[k]??={n:0,paired:0,first:0,early:0,changed:0,wrong:0,hit:0,hitPaired:0,three:0,missing:0}
    q.n++
    const {output,diag}=run[k]
    const transitions=output.filter(v=>v.transition),r=output.at(-1)
    const round=name==='roundtrip'
    const paired=!!back&&supported(link)
    if(paired)q.paired++
    const first=diag.transitions[0]===link&&transitions[0]?.ms>=s.end&&(!round||transitions[0].ms<=s.end+4000)
    if(transitions.length)q.changed++
    if(r.status!=='mapped')q.missing++
    if(name==='almost'){if(transitions.length)q.wrong++;continue}
    if(first)q.first++
    const early=transitions.some((v,i)=>v.ms<(i===0?s.end:s.last))
    if(early)q.early++
    const correct=diag.transitions.every((l,i)=>i===0?l===link:i===1&&round&&l===back)
    if(!correct)q.wrong++
    const end=round?link.from:link.to
    if(first&&!early&&correct&&transitions.length===(round?2:1)&&r.status==='mapped'&&r.floor===end.floor){
      if(distance(r.point,end.point)<=5){q.hit++;if(paired)q.hitPaired++}
      if(distance(r.point,end.point)<=3)q.three++
    }
  }
}
await stations((key,cfg,links,run)=>{
  const group=report.stations[key]={}
  for(const link of links){
    const back=links.find(x=>supported(x)&&equal(link.from,x.to)&&equal(link.to,x.from))
    for(const name of names){
      const s=input(cfg,link,name)
      const r=run(s.from,s.input,methods)
      for(const table of [group,report.total])score(table,link,name,s,r,back)
    }
  }
  console.log(key,names.map(name=>[name,...methods.map(k=>[group[name][k].hit,group[name][k].wrong])]))
})
save()
