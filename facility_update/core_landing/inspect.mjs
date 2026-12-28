import {visitCore} from '../core_surface/dataset.mjs'
import {prior} from '../floor_bank/experiment.mjs'
import {tracker as continuous,finish} from './model.mjs'
import {distance} from '../surface.mjs'

const rd=x=>Math.round(x*100)/100
await visitCore(row=>{
  const {map,grid,origin,probe,truth,observations,events,mode}=row
  if(mode!=='stairs')return
  const t=continuous({map,grid,origin,probe,prior},true)
  const rises=events.filter(e=>e.kind==='stairs')
  console.log(map.key,'events',events.map(e=>[e.kind,e.sample]))
  for(const {link:l,sample} of rises){
    let b=sample-1
    while(!truth[b])b--
    console.log('connection',b,sample,l.from.floor,l.to.floor,rd(distance(l.from.point,l.to.point)),rd(l.to.point[1]-l.from.point[1]),'start-gap',rd(distance(truth[b].point,l.from.point)),rd(truth[b].point[1]-l.from.point[1]))
    let z=0,k=0
    for(let i=b+1;i<=sample;i++){
      z+=Math.hypot(...observations[i].delta)
      k=Math.max(k,Math.abs(8434.5*Math.log(observations[i].pressure/observations[i-1].pressure)))
    }
    console.log('length/peak height',rd(z),rd(k))
  }
  const last=rises.map(e=>e.sample)
  for(const [i,o] of observations.entries()){
    const before=t.t.beam[0]
    const out=t.step(o)
    const p=t.t.beam[0]
    if(!p||last.some(j=>Math.abs(j-i)<=5)||i>=329&&i<=334||out.event){
      console.log(i,rd(Math.hypot(...o.delta)),rd(t.t.h.at(-1)-t.t.origin),rd((before?.w.point[1]??0)-t.t.origin),rd((p?.w.point[1]??0)-t.t.origin),p?.level,p&&grid.level(p.w.i),p&&grid.progress(p.w.i),p?.transit,!!p?.openFlight,p?.gate?.link.kind,out.pending,out.event?.kind,truth[i]&&p?rd(distance(p.w.point,truth[i].point)):null)
    }
    if(!p)break
  }
},{bridgeOptions:{finish}})
