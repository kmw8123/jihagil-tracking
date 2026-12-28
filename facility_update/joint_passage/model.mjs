import {norm} from '../surface.mjs'
import {simultaneous,restore} from '../lift_history/model.mjs'
import {consistentBeam,candidate} from '../lift_distance/model.mjs'
import {corners} from '../corridor_turn/model.mjs'
import {entrance} from '../gate_turn/model.mjs'
import {nearby,reconsider} from '../gate_memory/model.mjs'

const clear=p=>p&&!p.lift&&!p.cross&&!p.arrival&&!p.queue.length
const level=p=>clear(p)&&(p.node||p.arc?.kind==='walk')
const valid=(d,p)=>d?.length===2&&d.every(Number.isFinite)&&norm(d)<=1.500001&&
  Number.isFinite(p)&&p>=250&&p<=1150

// A single owner for the underlying filter. A restored filter inherits the
// callback but it always reads the new beam through the session's own slot.
export function passage({graph,origin,prior},{gate=true,lift=true}={}){
  const f=simultaneous({graph,origin,prior},['extended']),slot=f.cases[0]
  const recent=[],extra=[]
  let anchor=slot.t.beam,last=anchor,steps=[],ready=false,drop=0,wasStill=true
  let offered=0,remembered=0,first=null
  function clearWalk(){anchor=null;steps=[];ready=false;drop=0}
  if(gate)slot.t.corner=(g,p,d,opt)=>{
    const add=entrance(g,p,d,opt)
    if(p===slot.t.beam[0]){
      const old=reconsider(p,d,opt,recent)
      remembered+=old.length
      add.push(...old)
    }
    if(add.length){
      offered+=add.length
      first??=slot.t.clock
    }
    return corners(g,p,d,opt).concat(add)
  }
  function approach(x,still){
    const t=slot.t
    if(still&&!wasStill){
      ready=!!anchor&&drop<=4&&Math.abs(t.h.at(-1)-anchor[0].point[1])<=.35&&
        consistentBeam(t.beam.length?t.beam:last,anchor[0])
    }
    if(!still&&wasStill&&steps.length){
      if(ready&&!t.beam.length&&slot.stop&&!restore(slot.stop,x.delta,graph)){
        const plan=candidate(graph,prior,anchor,steps,slot.stop,x.delta)
        if(plan){slot.stop=plan;extra.push(x.ms)}
      }
      clearWalk()
    }
    if(!still&&anchor){
      if(steps.length>=1200)clearWalk()
      else steps.push(x.delta.slice())
    }
  }
  return {
    get beam(){return slot.t.beam},get attempts(){return slot.attempts},
    get offered(){return offered},get remembered(){return remembered},get first(){return first},
    get extra(){return extra.slice()},
    get diagnostic(){return {anchor,steps,ready,stop:slot.stop,historyLength:recent.length}},
    step({ms,delta,pressure}){
      if(ms!==slot.t.clock+500)throw Error('Nonconsecutive inputs')
      if(!valid(delta,pressure)){
        clearWalk();recent.length=0
        return f.step({ms,pressure:NaN,delta:[0,0]})[0]
      }
      const x={ms,pressure,delta:delta.slice()}
      const n=norm(delta),still=n<1e-8
      const keep=gate&&n>.05&&n<=1.5&&clear(slot.t.beam[0])
      const entries=keep?nearby(graph,slot.t.beam):[]
      if(lift)approach(x,still)
      const out=f.step(x)[0]
      const beam=slot.t.beam
      if(!keep||!beam.length||out.event||beam[0].lift)recent.length=0
      else{
        recent.push({entries,delta:x.delta})
        if(recent.length>16)recent.shift()
      }
      if(lift){
        if(out.event)clearWalk()
        if(!beam.length)drop++
        else{
          last=beam;drop=0
          if(!anchor&&!out.pending&&level(last[0])&&consistentBeam(last,last[0]))anchor=last
        }
        wasStill=still
      }
      return out
    }
  }
}
