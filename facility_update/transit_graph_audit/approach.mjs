// Local adapter for the lift entrance evidence step, not a full fare-aware
// route planner. Register the entire graph before generating test inputs.
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {fileURLToPath} from 'node:url'
import {extended} from '../maps/pc.mjs'
import {support,choose} from '../lift_reserve/model.mjs'
import {eligible,supported,walk,admissible} from './grid.mjs'
import {save} from './audit.mjs'
const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const prior=JSON.parse(readFileSync(new URL('../calibration.json',import.meta.url))).prior
const dir=[[1,0],[-1,0],[0,1],[0,-1]]
const key=(i,paid)=>2*i+Number(paid)

export function liftGraph(app,g,station){
  if(!station.pinned||!station.scene||g.data.station!==station.station)throw Error('Map drift')
  const label=i=>{
    const p=g.xyz(i)
    return app.stationFloorLabel(g.data.station,g.floor(i),p[1],p[2])
  }
  const points=new Map(),outgoing=new Map(),expanded=new Set(),services=[]
  let held=0,index=0
  function node(i,paid){
    const id=key(i,paid)
    if(!points.has(id)){
      points.set(id,{id,i,paid,floor:label(i),point:g.xyz(i)})
      outgoing.set(id,[])
    }
    return points.get(id)
  }
  for(const l of station.links.filter(v=>v.kind==='elevator'&&eligible(v))){
    const i=supported(g,label,l.from),j=supported(g,label,l.to)
    if(i<0||j<0||i===j||l.from.paid!==l.to.paid||l.from.floor===l.to.floor||
       l.from.paid&&!g.data.gates.length){
      held++
      continue
    }
    const a=node(i,l.from.paid),b=node(j,l.to.paid)
    const e={id:index++,kind:'elevator',a,b,link:l,axis:null}
    outgoing.get(a.id).push(e)
    services.push(e)
  }
  function next(a){
    if(!a||a!==points.get(a.id))return []
    if(expanded.has(a.id))return outgoing.get(a.id)
    expanded.add(a.id)
    for(let d=0;d<4;d++){
      const i=a.i,j=admissible(g,i,d)
      if(j<0||a.floor!==label(j))continue
      const b=node(j,a.paid)
      if(expanded.has(b.id))continue
      if(!walk(g,label,[i,j],0,a.paid)||!walk(g,label,[j,i],0,a.paid))continue
      const e={id:index++,kind:'walk',a,b,axis:dir[d],len:g.pitch}
      const f={id:index++,kind:'walk',a:b,b:a,axis:dir[d^1],len:g.pitch,back:e}
      e.back=f
      outgoing.get(a.id).push(e)
      outgoing.get(b.id).push(f)
    }
    return outgoing.get(a.id)
  }
  return {next,services,held}
}

function rays(graph,a,length){
  const paths=[]
  for(const axis of dir){
    let p=a,j=0
    for(;j<length;j++){
      const e=graph.next(p).find(e=>e.kind==='walk'&&e.axis===axis)
      if(!e||Math.abs(e.b.point[1]-a.point[1])>.3)break
      p=e.b
    }
    if(j===length)paths.push({node:p,axis})
  }
  return paths
}
export function testGraph(graph,pitch){
  const size=Math.round(1.5/pitch)
  const score={held:graph.held,loaded:graph.services.length,entryOnly:0,exitOnly:0,neither:0,
    eligibleRays:0,trials:0,correct:0,wrong:0,pending:0,anyHit:0,everyHit:0,ambiguous:0,flat:0,reverse:0}
  for(const e of graph.services){
    const origins=rays(graph,e.a,size),goals=rays(graph,e.b,size)
    if(!origins.length||!goals.length){
      ++score[origins.length?'entryOnly':goals.length?'exitOnly':'neither']
      continue
    }
    score.eligibleRays++
    let found=0
    const start=e.a.point[1],end=e.b.point[1]
    const n=Math.max(4,Math.ceil(Math.abs(end-start)/.5))
    const h=Array.from({length:n},(_,k)=>start+(k+1)*(end-start)/n)
    for(const {node,axis} of origins){
      const p={node,floor:node.floor,point:node.point,paid:node.paid,speedSD:prior.speed_log,
        key:'',queue:[],cost:0,since:10}
      const s=support(graph,[p],axis.map(x=>-x),true,node.point[1])
      for(const step of goals){
        score.trials++
        const d=step.axis.map(x=>.6*x)
        const pred=choose(s,h,d,graph)
        if(new Set(s.list.map(t=>t.e.link.directionId)).size>1)score.ambiguous++
        if(!pred)score.pending++
        else if(pred.e.link.directionId===e.link.directionId){score.correct++;found++}
        else score.wrong++
        if(choose(s,h.map(()=>start),d,graph))score.flat++
        if(choose(s,h.concat(h.slice().reverse(),start),d,graph))score.reverse++
      }
    }
    score.anyHit+=+(found>0)
    score.everyHit+=+(found===origins.length*goals.length)
  }
  return score
}

export function check(score){
  const s=score
  assert.equal(s.neither+s.entryOnly+s.exitOnly+s.eligibleRays,s.loaded)
  assert.equal(s.correct+s.pending+s.wrong,s.trials)
  assert.ok(s.everyHit<=s.anyHit&&s.anyHit<=s.eligibleRays)
  assert.equal(s.flat+s.reverse,0)
}
if(process.argv.includes('--probe-lifts')){
  const file=JSON.parse(readFileSync(new URL('summary.json',import.meta.url)))
  const out={scope:'conditional-lift-evidence',synthetic:true,fieldVerified:false,routeAuthorization:false,
    total:{},withMetric:{},stations:{}}
  for await(const _v of extended(root,null,(app,g,row)=>{
    const z=testGraph(liftGraph(app,g,row),g.pitch)
    check(z)
    assert.equal(z.held+z.loaded,file.stations[row.station].z.elevator)
    out.stations[row.station]=z
    for(const [k,n] of Object.entries(z)){
      out.total[k]=(out.total[k]??0)+n
      out.withMetric[k]=(out.withMetric[k]??0)+ +(n>0)
    }
    const n=Object.keys(out.stations).length
    if(n%20===0)console.log(n)
  })){}
  check(out.total)
  assert.deepEqual(Object.keys(out.stations).sort(),Object.keys(file.stations).sort())
  save('approach.json',out)
  console.log(JSON.stringify([out.total,out.withMetric]))
}
