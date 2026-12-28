// Geometry diagnostics only. No route search and no imported activity records.
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {register,exitCompatible} from './gate.mjs'

const read=path=>readFileSync(new URL(path,import.meta.url),'utf8')
const {prior}=JSON.parse(read('../calibration.json'))
function files(){
  const sources=['./gate.mjs','./scan.mjs','../lift_reserve/model.mjs','../calibration.json',
    '../corridor_graph/model.mjs','../corridor_graph/map.mjs','../core_surface/dataset.mjs']
  return Object.fromEntries(sources.map(k=>[k,createHash('sha256').update(read(k).replaceAll('\r\n','\n')).digest('hex')]))
}
function reachable(engine,graph){
  const found=new Set(engine.starts.filter(s=>s.kind==='exit'&&!s.paid)
    .flatMap(s=>graph.at({point:engine.point(s),floor:s.floor,paid:s.paid})))
  assert.ok(found.size>0)
  const arcs=[]
  for(const a of found)for(const e of graph.next(a)){
    found.add(e.b)
    arcs.push(e)
  }
  return arcs
}

function inspect(engine,graph){
  const arcs=reachable(engine,graph)
  const result={registered:graph.stats.kept.elevator??0,reachable:0,withIncoming:0,
    probes:0,authorised:0,withExit:0,compatible:0,held:0,reverse:0,wrongSide:0,
    wrongFloor:0,ambiguous:0,queue:0,wrongWay:0,missingToken:0,reversal:0,
    noExitMotion:0,uniquePermitted:0,uniqueCompatible:0}
  for(const lift of arcs.filter(a=>a.kind==='elevator')){
    result.reachable++
    const incoming=arcs.filter(e=>e.kind==='walk'&&e.b===lift.a)
    if(incoming.length)result.withIncoming++
    const first=lift.a.point[1],last=lift.b.point[1],sign=Math.sign(last-first)
    const outgoing=graph.next(lift.b).filter(e=>e.kind==='walk'&&e.axis)
    let ok=false,after=false
    for(const edge of incoming){
      const s=edge.len-Math.min(1,.5*edge.len),point=edge.a.point.map((v,i)=>v+(edge.b.point[i]-v)*s/edge.len)
      const p={point,arc:edge,s,since:s,paid:edge.a.paid,speedSD:prior.speed_log,key:'',
        floor:edge.a.floor,cost:0,queue:[]}
      const token=JSON.stringify([p.key,lift.link.directionId])
      const check=(beam=[p],heading=edge.axis)=>register(graph,beam,heading,first)
      const permitted=(...args)=>+(check(...args).permits[sign]===token)
      result.probes++
      result.reverse+=permitted([p],edge.axis.map(x=>-x))
      result.wrongSide+=permitted([{...p,paid:!p.paid}])
      result.wrongFloor+=permitted([{...p,floor:lift.b.floor}])
      result.ambiguous+=permitted([p,{...p,key:'other'}])
      result.queue+=permitted([{...p,queue:[{}]}])
      const reserve=check()
      if(reserve.permits[sign]!==token){result.held++;continue}
      ok=true
      result.authorised++
      if(!outgoing.length)continue
      result.withExit++
      const delta=outgoing[0].axis.map(x=>.5*x)
      const levels=[0,.25,.50,.75,1,1,1,1].map(k=>first+k*(last-first))
      const exit=(d=sign,k=token,h=levels,u=delta)=>+exitCompatible(reserve,d,k,h,u,graph)
      result.wrongWay+=exit(-sign)
      result.missingToken+=exit(sign,null)
      result.noExitMotion+=exit(sign,token,levels,[0,0])
      result.reversal+=exit(sign,token,[first,last,first,...levels])
      if(exit()){after=true;result.compatible++}
    }
    result.uniquePermitted+=+ok
    result.uniqueCompatible+=+after
  }
  for(const k of ['reverse','wrongSide','wrongFloor','ambiguous','queue','wrongWay',
    'missingToken','noExitMotion','reversal'])assert.equal(result[k],0,k)
  return result
}

const report={developmentOnly:true,fieldValidation:false,syntheticApproach:true,
  files:files(),stations:{}}
await visitCore(()=>{throw Error('No traces expected')},{
  allow:()=>false,
  compileStation(c,api,map,probe){
    const graph=fullMap(c,api,map,probe)
    report.stations[map.key]=inspect(c.engine,graph)
    return graph
  }
})
assert.equal(Object.keys(report.stations).length,2)
assert.deepEqual(files(),report.files)
const target=new URL('scan.json',import.meta.url)
const data=JSON.stringify(report,null,2)+'\n'
if(existsSync(target))assert.equal(read('scan.json').replaceAll('\r\n','\n'),data)
else writeFileSync(target,data,{flag:'wx'})
console.log(JSON.stringify(report.stations))
