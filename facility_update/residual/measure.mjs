import {fileURLToPath} from 'node:url'
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {audit} from '../route_evidence/audit.mjs'
import {adaptWalk} from '../route_evidence/stream.mjs'
import {materials} from '../floor_labels/source.mjs'
import {observations as city} from '../consensus/city.mjs'
import {perturb,split,reverse,run,grade,sum,timing} from '../floor_bank/experiment.mjs'
import {thirds} from '../subcell/measure.mjs'
import {oneTick} from '../height_hold/model.mjs'
import {distance} from '../surface.mjs'
import {residual} from './model.mjs'

const root=fileURLToPath(new URL('../../../station-guide/',import.meta.url))
const read=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)))

export function evaluate(points){
  const r={points:0,hit3:0,hit5:0,missed:0,wrongXY:0,wrongFloor:0,both:0,loss:0,back:0}
  let lost=false,lastGood=false
  for(const p of points){
    r.points++
    const good=!p.pending && p.same && p.d<=5
    if(p.pending)r.missed++
    else if(good){
      r.hit5++
      if(p.d<=3)r.hit3++
    }else if(!p.same && p.d>5)r.both++
    else if(!p.same)r.wrongFloor++
    else r.wrongXY++
    if(!good&&!lost){r.loss++;lost=true}
    if(good&&lost&&lastGood){r.back++;lost=false}
    lastGood=good
  }
  assert.equal(r.points,r.hit5+r.missed+r.both+r.wrongXY+r.wrongFloor)
  return r
}
export function markers(t,s,track){
  const refs=[]
  for(const [i,state] of track.entries()){
    const j=s.reference[i]
    if(j===null)continue
    const ref=t.walk[j]
    refs.push({pending:state.pending,same:state.floor===t.grid.floor(ref.i),d:distance(state.point,ref.point)})
  }
  return evaluate(refs)
}

export function controls(s,t){
  const at=s.reference.findIndex(i=>i!==null&&i>=t.gate)
  assert.ok(at>0)
  const before=s.observations.slice(0,at)
  for(let i=0;i<12;i++)before.push({ms:before.length*500,delta:[0,0],pressure:before.at(-1).pressure})
  return {before,
      missing:s.observations.map(o=>({...o,pressure:null})),
      inverted:s.observations.map(o=>({...o,pressure:1e6/o.pressure})),
      flat:s.observations.map(o=>({...o,pressure:1000}))}
}
export function evaluateControls(s,t,types,negative){
  for(const [k,observations] of Object.entries(controls(s,t))){
    for(const [name,T] of Object.entries(types)){
      const path=run(T,t,{...s,observations})
      sum(negative,k+'_'+name,{n:1,gate:+path.some(q=>q.event?.kind==='gate'),
                  level:+path.some(q=>q.movement||q.event&&q.event.kind!=='gate')})
    }
  }
}

export async function experiment(make,scenarios,old,notify=()=>{}){
  const totals={},negative={},processing={},points={},paired={},times={},perStation={}
  await audit(root,t=>{
    const cert=materials(root,t.grid,t.map),types=make(t,cert)
    const station=perStation[t.map.station]={}
    const s=adaptWalk(t)
    function trial(k,t,u){
      let base
      for(const [name,T] of Object.entries(types)){
        const track=run(T,t,u,times[name]??=[])
        const key=k+'_'+name
        const m=markers(t,u,track)
        const r=grade(t,u,track)
        assert.equal(m.hit5,r.within)
        assert.equal(m.points,r.ticks)
        sum(totals,key,r);sum(points,key,m)
        sum(station,key,{pass:r.pass,early:r.early,hit5:m.hit5,points:m.points})
        if(name==='baseline')base=r
        else sum(paired,key,{gained:+(!base.pass&&r.pass),lost:+(base.pass&&!r.pass)})
        if(['clean','split','third','reverse'].includes(k)){
          const observations=u.observations.slice(0,Math.floor(track.length/2))
          assert.deepEqual(run(T,t,{...u,observations}),track.slice(0,observations.length))
        }
      }
    }
    trial('clean',t,s)
    trial('drift',t,{...s,observations:city({truth:s.observations.map(r=>({step:r.delta,h:-8434.5*Math.log(r.pressure/1000)}))},'drift')})
    trial('split',t,split(s));trial('third',t,thirds(s))
    if(t.map.station==='st-1019'){
      const b=reverse(t)
      trial('reverse',b,adaptWalk(b))
    }
    for(const [name,start,end] of scenarios){
      for(let i=start;i<=end;i++)trial(name,t,{...s,observations:perturb(s.observations,i)})
      notify(t.map.station,name)
    }
    evaluateControls(s,t,types,negative)
  })
  for(const [key,r] of Object.entries(old))assert.deepEqual(totals[key],r)
  for(const k of Object.keys(times))processing[k]=timing(times[k])
  return {development:true,measured:false,totals,points,paired,perStation,negative,processing}
}
export function measure(notify){
  const old=read('../height_hold/summary.json').totals
  const controls=Object.fromEntries(Object.entries(old).filter(([k])=>k.endsWith('_held')).map(([k,r])=>[k.replace('_held','_baseline'),r]))
  return experiment(({grid},c)=>({baseline:oneTick(grid,c),short:residual(grid,c,false),all:residual(grid,c)}),
      [['fresh',17,24],['new',25,32],['separate',33,48],['extra',49,64]],controls,notify)
}
export function store(out,here){
  writeFileSync(new URL('summary.json',here),JSON.stringify(out,null,2)+'\n',{flag:'wx'})
  console.log(Object.entries(out.totals).map(([k,r])=>[k,r.pass,r.early,r.within]))
  console.log(out.negative,out.processing)
}
if(process.argv.includes('--residual-scan'))store(await measure(console.log),import.meta.url)
