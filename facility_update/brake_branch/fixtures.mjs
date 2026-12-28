// Transient, in-memory fixtures only. Never serialise real gate keys or positions.
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {register} from './gate.mjs'
import {readFileSync} from 'node:fs'
const {prior}=JSON.parse(readFileSync(new URL('../calibration.json',import.meta.url)))
function reachable(engine,graph){
  const found=new Set(engine.starts.filter(s=>s.kind==='exit'&&!s.paid)
    .flatMap(s=>graph.at({point:engine.point(s),floor:s.floor,paid:s.paid})))
  if(!found.size)throw Error('Root missing')
  const arcs=[]
  for(const a of found)for(const e of graph.next(a)){
    found.add(e.b)
    arcs.push(e)
  }
  return arcs
}


const cases=[]
await visitCore(()=>{throw Error('No routes expected')},{
  allow:()=>false,
  compileStation(c,api,map,probe){
    const graph=fullMap(c,api,map,probe)
    const arcs=reachable(c.engine,graph)
    for(const lift of arcs.filter(a=>a.kind==='elevator')){
      const sign=Math.sign(lift.b.point[1]-lift.a.point[1])
      for(const edge of arcs.filter(e=>e.kind==='walk'&&e.b===lift.a)){
        const remaining=Math.min(1,.5*edge.len),s=edge.len-remaining
        const point=edge.a.point.map((v,i)=>v+(edge.b.point[i]-v)*s/edge.len)
        const p={point,arc:edge,s,since:s,paid:edge.a.paid,speedSD:prior.speed_log,key:'',
          floor:edge.a.floor,cost:0,queue:[]}
        const reserve=register(graph,[p],edge.axis,lift.a.point[1])
        const key=JSON.stringify([p.key,lift.link.directionId])
        const budget=Math.min(10,3*prior.speed_log*Math.sqrt(5.4*s))
        const status=reserve.permits[sign]===key?'open':budget<remaining?'budget':'other'
        const permits={}
        for(const [d,k] of Object.entries(reserve.permits))
          permits[d]=JSON.stringify(['',k===key?'registered':'alternative'+d])
        cases.push({permits,sign,status})
      }
    }
    return graph
  }
})
process.stdout.write(JSON.stringify(cases))
