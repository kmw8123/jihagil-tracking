// Browser/WebView entry point. Supply the two frozen byte arrays once at startup.
import {loadWeights} from '../carry_pressure/portable.mjs'
import {LiftDetector} from '../lift_link/detector.mjs'
import {readForest,Inertial,Magnitudes} from './inertial.mjs'

const INERTIAL='3377b4493c7e3dac4490949cbe66f64b0f1c219135a49a80ff8c25dcaa58dacb'
const PRESSURE='c683333ed50cc992c17b3c49863d3792d6e748df62e6705a0272f6671be83905'

function check(ok){if(!ok)throw new RangeError('Invalid observation or clock')}
export async function loadLift(inertialBytes,pressureBytes){
  const forest=await readForest(inertialBytes,INERTIAL)
  const prior=await loadWeights(pressureBytes,PRESSURE)
  return Object.freeze({newSession:()=>new LiveSession(forest,prior)})
}


// Only the current decision batch is returned. No session history is retained.
export class Fusion {
  constructor(){
    this.now=-Infinity
    this.valid=-Infinity
    this.deadline=null
    this.pending=[]
    this.lastTick=-1
  }
  flush(out){
    if(this.pending.length){
      const top=this.pending.reduce((a,b)=>a.score>=b.score?a:b)
      let run=0,last=-2,longest=0
      for(const e of this.pending){
        run=e.direction===top.direction?(last===e.tick-1?run+1:1):0
        longest=Math.max(run,longest)
        last=e.tick
      }
      if(longest>=3 && top.score>=.90)out.wait.push([this.deadline,top.direction])
    }
    this.deadline=null
    this.pending=[]
  }
  update(t,p=null,alarms=[]){
    check(Number.isFinite(t) && t>=0 && t>this.now)
    if(p)check([0,1].includes(p[0]) && [0,1,-1].includes(p[1]) && (!p[1] || p[0]))
    let tick=this.lastTick
    for(const e of alarms){
      check(Number.isSafeInteger(e.tick) && e.tick>tick && [-1,1].includes(e.direction) &&
          Number.isFinite(e.score) && e.score>=.75 && e.score<=1)
      tick=e.tick
    }
    this.lastTick=tick
    this.now=t
    const out={pressure:[],immediate:[],wait:[]}
    if(this.deadline!==null && this.deadline<t)this.flush(out)
    if(p?.[0]){
      this.valid=t
      this.pending=[]
      this.deadline=null
      if(p[1])for(const k in out)out[k].push([t,p[1]])
    }
    for(const e of alarms){
      if(t-this.valid<=2)continue
      out.immediate.push([t,e.direction])
      if(this.deadline===null)this.deadline=t+2
      this.pending.push({...e})
    }
    if(this.deadline!==null && this.deadline<=t)this.flush(out)
    return out
  }
}


export class LiveSession {
  constructor(forest,prior){
    this.press=new LiftDetector(prior)
    this.magnitude=new Magnitudes()
    this.inertial=new Inertial(forest)
    this.fusion=new Fusion()
    this.origin=null
    this.failed=false
  }
  // ms is the monotonically increasing common delivery clock in 500 ms ticks.
  // Observation times are seconds. The caller consumes only newly emitted events.
  update(ms,packet={}){
    check(!this.failed)
    try{
      const {acc=[],gyro=[],pressure=[]}=packet
      const obs=this.press.update(ms,{acc,gyro,pressure})
      if(this.origin===null){
        const first=Math.min(acc[0]?.[0]??Infinity,gyro[0]?.[0]??Infinity,pressure[0]?.[0]??Infinity)
        this.origin=Math.min(first,ms/1000)
      }
      const p=this.press.pressure.filter(x=>x[1]>0)
      const fresh=p.length>=8 && ms/1000-p.at(-1)[0]<=1 && p.at(-1)[0]-p[0][0]>1
      const approval=[Number(fresh),obs.direction]
      const batches=new Map(),end=ms/1000-this.origin
      for(const row of acc){
        this.magnitude.push(row,(t,bin)=>{
          const event=this.inertial.update(bin)
          if(event?.alarm){
            const at=t-this.origin
            if(!batches.has(at))batches.set(at,[])
            batches.get(at).push(event)
          }
        })
      }
      if(!batches.has(end))batches.set(end,[])
      const out=[]
      for(const [now,alarms] of batches){
        const decision=this.fusion.update(now,now===end?approval:null,alarms)
        for(const [relative,direction] of decision.wait){
          out.push({direction,decisionTime:relative+this.origin,deliveredMs:ms})
        }
      }
      return out
    } catch(err) {
      this.failed=true
      throw err
    }
  }
}
