import assert from 'node:assert/strict'
import {WalkSession} from '../../imu_bridge/live.mjs'
import {Bridge} from '../../app_stream/receiver.mjs'
import {Axis} from '../../app_stream/axis.mjs'
import {pace,time,slope,unitAt,ids,vertical,walk as locomotion} from './cache.mjs'
import {attach} from './session.mjs'

export function replay(cfg,start,heading,Detector,rows,events,observe){
  const station=ids[cfg.key],output=[],diag={transitions:[]}
  const create=()=>({pace,heading,weights:time,unit:unitAt(cfg,start)})
  const opt={Detector,coef:slope,observe:r=>{
    if(r.result.state==='arrived')diag.transitions.push(r.result.link)
    observe?.(r)
  }}
  if(events){
    const bridge=new Bridge({station,token:1,create,decorate:(w,s)=>
      attach(w,s,cfg,vertical,{...opt,locomotion,axis:new Axis()})})
    bridge.accept({token:1,kind:'start',baro:true})
    try{for(const packet of events)output.push(...bridge.accept(packet))}
    finally{bridge.end()}
  }else{
    const s=create(),w=new WalkSession(s)
    let i=0
    const feed={newSession:()=>({update(batch){
      assert.equal(batch.seconds,rows[i].e.seconds)
      return {...rows[i].e}
    },close(){}})}
    w.sensor={step:()=>{const p=rows[i].p;return p&&{...p,delta:p.delta.slice()}}}
    const session=attach(w,s,cfg,feed,opt)
    try{for(;i<rows.length;i++){
      const {e,pressure,receivedNs}=rows[i]
      const o=session.step({station,seconds:e.seconds,pressure})
      if(o)output.push({...o,receivedNs})
    }}finally{session.close()}
  }
  return {output,diag}
}
