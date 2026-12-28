import {visitCore} from '../core_surface/dataset.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {finish} from '../core_landing/model.mjs'
import {recovered,source,consistent,entrance} from '../stair_recovery/model.mjs'
import {distance} from '../surface.mjs'

function report(h,input){
  const {map,grid,probe,prior}=input
  if(h.length<3)return 'short'
  const a=h[0].before
  const y=h.map(o=>a.origin-8434.5*Math.log(o.s.pressure/a.ref))
  const near=map.links.filter(l=>['stairs','escalator'].includes(l.kind)&&
    Math.abs(l.from.point[1]-a.h.at(-1))<=.30&&consistent(l,h.map(q=>q.s),prior,y))
  if(!near.length)return 'direction/height'
  const tests=near.flatMap(l=>a.beam.map(p=>({d:distance(p.w.point,l.from.point),p,l,r:entrance(grid,probe,p,l,prior)})))
  const ok=tests.filter(q=>q.r)
  const d=Math.round(Math.min(...tests.map(t=>t.d))*100)/100
  if(!ok.length)return ['entry',d,Math.round(Math.sqrt(2*a.beam[0].length)*prior.speed_log*2*100)/100]
  const result=source(h,input)
  const weight=ok.reduce((s,q)=>s+Math.exp(-q.p.cost),0)/a.beam.reduce((s,p)=>s+Math.exp(-p.cost),0)
  return [result?'fits':'reject',new Set(ok.map(q=>q.l.id)).size,ok.length,a.beam.length,d,Math.round(weight*100)]
}

let next=0
await visitCore(row=>{
  const {map,grid,probe,origin,observations}=row
  const input={map,grid,probe,origin,prior}
  const once=next++
  if(!once)return
  for(const seed of [19109+once*2,19110+once*2]){
    const f=recovered(input)
    const before=f.recover
    f.recover=function(){
      const event=before.call(this)
      if(!this.t.beam.length||this.interventions.length){
        const stored=[...this.saved,this.history.at(-1)]
        console.log(seed,this.t.clock/500,this.history.length,stored.length,this.v.wait.length,
          [3,4,5,6].map(n=>report(stored.slice(-n),input)))
      }
      return event
    }
    for(const o of perturb(observations,seed)){
      f.step(o)
      if(!f.t.beam.length)break
    }
  }
},{limit:4,bridgeOptions:{finish},allow:(site,kind)=>site==='wangsimni'&&kind==='stairs'})
