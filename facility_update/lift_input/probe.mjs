// Probe confirmed elevation inside an exact zero-delta run, starting at each
// registered elevator. Geometry and synthetic starting condition only.
import {readFileSync} from 'node:fs'
import {visitCore} from '../core_surface/dataset.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {turn} from '../corridor_turn/model.mjs'

const {prior}=JSON.parse(readFileSync(new URL('../calibration.json',import.meta.url)))
export async function geometry(){
  const stations=[]
  await visitCore(()=>{throw Error('Unexpected route')},{
    allow:()=>false,
    compileStation(c,api,map,probe){
      const graph=fullMap(c,api,map,probe)
      const nodes=new Set(c.engine.starts.filter(n=>n.kind==='exit'&&!n.paid)
        .flatMap(n=>graph.at({point:c.engine.point(n),floor:n.floor,paid:n.paid})))
      const origins=[],heights=[]
      for(const n of nodes){
        let start=false
        for(const e of graph.next(n)){
          nodes.add(e.b)
          if(e.kind==='elevator'&&e.link.eligible&&e.link.directionKnown&&
             !e.link.simulationOnly&&!e.link.observationOnly&&e.a.paid===e.b.paid){
            start=true
            heights.push(e.b.point[1]-e.a.point[1])
          }
        }
        if(start)origins.push({graph:{next:graph.next,at:()=>[n]},origin:n,prior})
      }
      if(!origins.length||heights.length!==graph.stats.kept.elevator)
        throw Error('Unexpected elevator inventory')
      stations.push({key:map.key,origins,count:heights.length,
        min:Math.min(...heights.map(Math.abs)),max:Math.max(...heights.map(Math.abs))})
      return graph
    }
  })
  return stations.sort((a,b)=>a.key.localeCompare(b.key))
}

export class Probe {
  constructor(stations){this.stations=stations;this.last=null;this.live=null}
  step({delta,pressure}){
    const prev=this.last
    this.last=pressure
    if(!Number.isFinite(pressure)||Math.hypot(...delta)>=1e-8){
      this.live=null
      return this.stations.map(()=>0)
    }
    if(!this.live){
      this.live=this.stations.map(({origins})=>origins.map(q=>{
        const t=turn(q)
        if(prev!=null)t.step({ms:0,delta:[0,0],pressure:prev})
        return t
      }))
    }
    return this.live.map(cohort=>{
      let mask=0
      for(const t of cohort){
        if(!t.beam.length)continue
        const r=t.step({ms:t.clock+500,delta,pressure})
        if(!r.event)continue
        if(r.event.kind!=='elevator')throw Error('Unexpected zero-motion event')
        mask|=r.event.to.point[1]>r.event.from.point[1]?1:2
        t.beam=[]
      }
      return mask
    })
  }
}
