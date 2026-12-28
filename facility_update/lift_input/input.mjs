// Continuous, causal half-second adapter. No station, route, activity or target height.
const validP=p=>Number.isFinite(p)&&250<=p&&p<=1150
const dz=(p0,p)=>validP(p0)&&validP(p)?-8434.5*Math.log(p/p0):0
const sign=(x,m)=>x>=m?1:x<=-m?-1:0
const quiet=b=>b?.slice(0,3).length===3&&b.slice(0,3).every(Number.isFinite)&&b[1]<=.30&&b[2]<=.40
const vote=b=>quiet(b)?sign(b[0]-9.81,.28):0
const stable=a=>a.length===4&&Math.max(...a)-Math.min(...a)<.48&&Math.abs(a[0]-a[3])<.30
const zero=d=>Math.hypot(...d)<1e-8

// Same pressure + opposite pulse timing as lift_imu_evidence.detector.
export class Pulse {
  n=0; h=[]; last=null; trend=0; motion=0; pr=0; ar=0; pending=null; riding=null
  step(b){
    this.n++
    const p=validP(b[3])?b[3]:null
    const q=p&&this.last?(p+this.last)/2:(p??this.last)
    this.last=p
    this.h.push(q)
    if(this.h.length>13)this.h.shift()
    const t=sign(this.h.length===13?dz(this.h[0],q):0,.55),a=vote(b)
    this.pr=t===this.trend?this.pr+1:1
    this.ar=a===this.motion?this.ar+1:1
    this.trend=t;this.motion=a
    const pulse=this.ar===2?a:0
    let start=0,brake=0
    if(this.riding&&this.n-this.riding.i>80)this.riding=null
    if(this.pending&&this.n-this.pending.i>16)this.pending=null
    if(this.riding){
      const {i,d,base}=this.riding
      if(pulse===-d&&this.n-i>=4&&d*dz(base,q)>=.55){
        this.riding=null;brake=d
      }
    }else if(pulse)this.pending=this.h.length>=3?{i:this.n,d:pulse,base:this.h.at(-3)}:null
    if(this.pending&&t===this.pending.d&&this.pr>=2&&t*dz(this.pending.base,q)>=.55){
      this.riding=this.pending;this.pending=null;start=t
    }
    return [start,brake]
  }
}

function tokens(p){
  const result={}
  for(const sign of [1,-1])if(typeof p?.[sign]==='string'&&p[sign])result[sign]=p[sign]
  if(result[1]&&result[1]===result[-1])return {}
  return result
}

// Separate state for each hypothesis. Never rewrite another branch.
class Latch {
  constructor(strict){this.strict=strict;this.hold=null}
  step({p,prev,v,soft,permitted,impulse,quietNow}){
    if(!validP(p)||v>.35||!soft||!Object.keys(permitted).length){
      this.hold=null
      return false
    }
    if(!this.hold){
      if(!quietNow||!validP(prev)||(this.strict&&!impulse))return false
      const d=this.strict?impulse:0
      if(d&&!permitted[d])return false
      this.hold={p0:prev,allowed:{...permitted},dir:d,n:0,peak:0,confirmed:false,tail:[]}
    }
    const a=this.hold
    for(const d of [1,-1])if(permitted[d]!==a.allowed[d])delete a.allowed[d]
    const height=dz(a.p0,p),direction=sign(height,.55)
    if(!a.dir&&direction)a.dir=direction
    const y=a.dir*height
    a.n++
    if(!Object.keys(a.allowed).length||a.dir&&!a.allowed[a.dir]||y<a.peak-.48||
       a.n>40||a.n>8&&!a.confirmed){
      this.hold=null
      return false
    }
    if(y>=.55)a.confirmed=true
    a.peak=Math.max(a.peak,y)
    a.tail.push(height)
    if(a.tail.length>4)a.tail.shift()
    if(a.confirmed&&y>=1.5&&stable(a.tail))this.hold=null
    return true
  }
}

export const methods=['walk','vertical','departure','quiet','pulse']
// ms follows Displacement.step. Map clocks start at ms=0 for the first sample.
export class LiftInput {
  ms=0; detector=new Pulse(); previous=null; permit=null
  relaxed=new Latch(false); strict=new Latch(true)
  step({ms,delta,motion,pressure,axis,bins},doors={}){
    if(ms!==this.ms+500||!Array.isArray(delta)||delta.length!==2||!delta.every(Number.isFinite)||
       Math.hypot(...delta)>.9250001||!['missing','moving','stopped'].includes(motion)||
       motion!=='moving'&&Math.hypot(...delta)!==0||
       !Array.isArray(bins)||bins.length>2||!bins.every(b=>b.length===4)||
       ![-1,0,1].includes(axis.signed))throw Error('Unexpected sensor frame')
    const p=motion!=='missing'&&validP(pressure)?pressure:null
    const permitted=p===null?{}:tokens(doors)
    const sensor=bins.map(b=>this.detector.step(b))
    if(bins.length<2)this.detector=new Pulse()
    const departure=sensor.find(z=>z[0])?.[0]??0
    const brake=sensor.find(z=>z[1])?.[1]??0
    if(departure)this.permit=permitted[departure]??null
    const d=brake||this.detector.riding?.d
    if(!d||permitted[d]!==this.permit)this.permit=null
    const active=!!this.permit
    if(brake)this.permit=null
    const pair=bins.length===2&&vote(bins[0])===vote(bins[1])?vote(bins[0]):0
    const along=axis.quiet?axis.signed:0
    const impulse=pair*along<0?0:(along||pair)
    const quietNow=axis.quiet||bins.length===2&&bins.every(quiet)
    const soft=quietNow||bins.length===2&&bins.every(b=>
      b.slice(0,3).every(Number.isFinite)&&b[1]<=.55&&b[2]<=.65)
    const observation={p,prev:this.previous,v:Math.hypot(...delta),soft,
      permitted,impulse,quietNow}
    const suppress=[false,!!(impulse&&Object.keys(permitted).length),active,
      this.relaxed.step(observation),this.strict.step(observation)]
    const packets=Object.fromEntries(methods.map((k,j)=>[k,{
      ms:ms-500,delta:suppress[j]?[0,0]:delta.slice(),pressure:p
    }]))
    this.previous=p
    this.ms=ms
    return {packets,departure,brake}
  }
}

// Reports conditions reached at this tick only. No floor is assigned.
export class Stop {
  previous=null; run=null
  step({delta,pressure}){
    const before=this.previous
    this.previous=pressure
    if(!validP(pressure)||!zero(delta)){
      this.run=null
      return [0,0]
    }
    this.run??={p0:before??pressure,tail:[],dir:0,n:0,peak:0,swept:false,settled:false}
    const a=this.run,y=dz(a.p0,pressure)
    a.n++
    a.tail.push(y)
    if(a.tail.length>4)a.tail.shift()
    if(!a.dir)a.dir=sign(y,.32)
    if(a.dir*y<a.peak-.48){
      this.run={p0:pressure,tail:[0],dir:0,n:1,peak:0,swept:false,settled:false}
      return [0,0]
    }
    a.peak=Math.max(a.peak,a.dir*y)
    if(a.n<4||a.dir*y<1.5)return [0,0]
    const rise=a.swept?0:a.dir,done=!a.settled&&stable(a.tail)?a.dir:0
    a.swept=true
    if(done)a.settled=true
    return [rise,done]
  }
}
