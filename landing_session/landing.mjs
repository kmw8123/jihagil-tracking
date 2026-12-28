// Hypotheses are created at the *previous* grounded position. Horizontal motion
// and barometric evidence are observations, never an instruction to use a link.
import {calibrate} from './shortening.mjs'
const flat=(a,b)=>Math.hypot(a[0]-b[0],a[2]-b[2])
const height=(a,b)=>Math.abs(a[1]-b[1])
const span=a=>Math.max(...a)-Math.min(...a)
function reachable(config,at,end){
  const p=at.point
  if(at.floor!==end.floor||at.paid!==end.paid||flat(p,end.point)>1.2||height(p,end.point)>.65)return false
  const q=config.support(end)
  if(!q.grounded||!q.roundTrip)return false
  if(flat(p,q.point)<.01)return height(p,q.point)<.15
  // Probe on a separate walk to avoid crossing a gate in the actual session.
  let test
  try{test=(config.probe??config.open)(at)}catch{return false}
  let a=test.point
  if(flat(a,p)>.05||height(a,p)>.15)return false
  const n=Math.ceil(flat(p,q.point)/.1)
  for(let k=n;k>0;k--){
    const b=a.map((x,i)=>i===1?x:x+(q.point[i]-x)/k)
    const next=test.walk(a,b,at.floor)
    if(!next||flat(next,b)>.03||height(next,a)>.30||test.paid()!==at.paid)return false
    a=next
  }
  return flat(a,q.point)<=.03&&height(a,q.point)<=.15
}

function seed(link,e,at){
  let run=0
  const path=[]
  for(let i=1;i<link.points.length;i++){
    const a=link.points[i-1],b=link.points[i],d=flat(a,b)
    if(d>1e-6)path.push({a,d,run,x:(b[0]-a[0])/d,z:(b[2]-a[2])/d})
    run+=d
  }
  const dy=link.to.point[1]-link.from.point[1]
  return {link,path,run,dy,sign:Math.sign(dy),start:e.seconds,y:e.heightM,
     p:at.point.slice(),along:0,travel:0,peak:0,directed:false,classified:false,active:false,settle:[]}
}
function project(c,delta){
  const d=Math.hypot(...delta)
  c.travel+=d
  c.p[0]+=delta[0];c.p[2]+=delta[1]
  if(c.link.kind==='elevator')return flat(c.p,c.link.from.point)<=1.35&&c.travel<=2
  if(!c.path.length)return false
  let best=Infinity,progress=0
  for(const {a,d:len,run,x,z} of c.path){
    const dx=c.p[0]-a[0],dz=c.p[2]-a[2]
    const l=Math.min(len,Math.max(0,dx*x+dz*z))
    if(run+l>c.along+d+.25||run+l>c.travel+.25)continue
    const error=Math.hypot(dx-l*x,dz-l*z)
    if(error<best){best=error;progress=run+l}
  }
  if(best>1.35||progress<c.along-.55)return false
  c.along=progress
  return c.travel<=c.run+2.5
}
// Only resolve a disagreement on a stair, without ever authorizing a lift.
// Look at the full original inventory even if an alternative was pruned.
function walkingSupport(c,e,h,prior,policy,config){
  if(policy==='baseline'||c.link.kind!=='stairs')return false
  const rising=h-(c.lastHeight??0)>.05
  const forward=c.along-prior
  if(e.walking===true&&rising&&forward>0){
    c.contiguous=(c.contiguous??0)+1
    c.moving=(c.moving??0)+forward
  }else{
    c.contiguous=0;c.moving=0
  }
  if(c.contiguous>=3)c.covered=Math.max(c.covered??0,c.moving)
  c.lastHeight=h
  if(!(c.covered>=3))return false
  for(const link of config.links){
    if(link.kind!=='elevator'||link.from.floor!==c.link.from.floor||link.from.paid!==c.link.from.paid)continue
    const d=flat(link.from.point,c.link.from.point)
    if(d>5)continue
    if(policy!=='bothEnds'||d<=2.4||c.covered<5)return false
    if(link.to.floor===c.link.to.floor&&(flat(link.to.point,c.link.to.point)<=5||flat(link.to.point,c.p)<=5))return false
  }
  return true
}
function shaft(c,e,h,delta){
  const a=e.axis
  if(!a?.quiet||e.walking||c.link.kind!=='elevator')return false
  const hold=c.hold
  if(!hold.depart){
    if(a.signed===0&&Math.hypot(...delta)<1e-5){hold.still++;return true}
    if(hold.still<2||a.signed!==c.sign||h>.65)return false
    c.entered=true
    hold.depart=1
    return true
  }
  if(hold.depart<2&&a.signed!==c.sign)return false
  if(a.signed===c.sign){
    if(hold.brake||hold.coast)return false
    hold.depart++
  }else if(a.signed===-c.sign){
    if(h<1.5||hold.ended)return false
    hold.brake++
  }else{
    hold.coast=true
    if(hold.brake){
      if(hold.brake<2)return false
      hold.ended=true
    }
  }
  return true
}

function advance(c,e,delta,stable,policy,config){
  const prior=c.along
  const h=c.sign*(e.heightM-c.y)
  if(c.hold){
    if(!shaft(c,e,h,delta))return false
    delta=[0,0]
  }
  if(c.calibration)delta=calibrate(c,e,h,delta)
  if(e.seconds-c.start>75||h<-.65||h>Math.abs(c.dy)+1.6||!project(c,delta))return false
  c.peak=Math.max(c.peak,h)
  if(c.peak-h>.8)return false
  const lift=c.link.kind==='elevator'
  if((c.directed&&e.direction===-c.sign)||(lift&&e.liftDirection===-c.sign))return false
  if(h>=1.5&&e.direction===c.sign)c.directed=e.seconds
  if(c.directed&&e.seconds-c.directed>12)return false
  if(h>=1.5&&e.liftDirection===c.sign&&e.liftEvents?.some(x=>
    x.direction===c.sign&&x.decisionTime>c.start&&x.decisionTime<=e.seconds&&
    x.deliveredMs===e.seconds*1000))c.classified=e.seconds
  if(c.classified&&e.seconds-c.classified>12)c.classified=false
  const entered=lift||c.along>=.5
  c.active=c.directed&&entered&&(!c.hold||c.hold.depart>=2)
  const tolerance=Math.max(.65,Math.min(1.5,.15*Math.abs(c.dy)))
  c.compatible=c.active&&h>=1.5&&Math.abs(h-Math.abs(c.dy))<=tolerance
  c.settle=c.compatible?c.settle.slice(-2).concat(h):[]
  const plateau=c.settle.length===3&&span(c.settle)<=.35&&Math.abs(h-c.settle[0])<=.12
  const near=c.run-c.along<=1.2&&flat(c.p,c.link.to.point)<=1.2
  c.walking=walkingSupport(c,e,h,prior,policy,config)
  c.ready=c.compatible&&stable&&plateau&&(lift?(c.classified&&(!c.hold||c.hold.ended)):
    ((!c.classified||c.walking)&&(c.link.kind==='escalator'||(near&&c.along>=.65*c.run))))
  return true
}

export class Landing{
  constructor(config,{diagnostic=false,policy='baseline',stride=false}={}){
    if(!['baseline','distant','bothEnds'].includes(policy))throw Error('Unknown collision policy')
    this.policy=policy
    this.stride=stride
    this.config=config
    this.diagnostic=diagnostic
    this.last=0;this.lost=false;this.reset()
  }
  reset(){
    this.candidates=[]
    this.recent=[]
    this.base=null
    this.time=null
    this.previous=null
    this.pending=false
  }
  step(at,packet,e){
    this.last+=.5
    if(e.seconds!==this.last||!e.updated||packet.ms!==this.last*1000||
       !Array.isArray(packet.delta)||packet.delta.length!==2||!packet.delta.every(Number.isFinite))
      throw Error('Unsynchronised observations')
    const valid=e.pressureReady&&Number.isFinite(e.heightM)&&Number.isFinite(e.baseSeconds)&&
      Number.isFinite(e.pressureSeconds)&&e.pressureSeconds<=e.seconds&&e.pressureSeconds>e.seconds-.5&&
      (this.time===null||e.pressureSeconds>this.time)
    // Preserve through one missing pressure slot only when the IMU is
    // continuous and the sensor feed still retains the original baseline.
    if(this.pending&&!this.lost&&packet.motion!=='missing'&&!e.pressureReady&&
       e.baseSeconds===this.base&&this.previous&&e.seconds-this.previous.seconds===.5){
      this.recent=[]
      this.candidates=this.candidates.filter(c=>{
        if(c.calibration||c.hold)return false
        c.settle=[]
        c.moving=0;c.contiguous=0;c.lastHeight=undefined;c.covered=0
        return project(c,packet.delta)
      })
      return {state:'pending'}
    }
    if(packet.motion==='missing'||!valid||e.baseSeconds!==this.base){
      // Once in transit, a broken pressure reference cannot establish any floor.
      this.lost ||= this.pending
      this.reset()
      if(packet.motion==='missing'||!valid)return {state:this.lost?'unknown':'plane'}
    }
    if(this.lost)return {state:'unknown'}
    const previous=this.previous
    this.base=e.baseSeconds;this.time=e.pressureSeconds
    this.recent.push(e.heightM)
    if(this.recent.length>3)this.recent.shift()
    const stable=this.recent.length===3&&span(this.recent)<=.35
    this.previous={seconds:e.seconds,heightM:e.heightM,stable}
    if(!this.pending&&previous?.stable&&at.usable!==false){
      for(const link of this.config.links){
        if(link.from.floor===link.to.floor||link.to.paid!==link.from.paid||
           this.candidates.some(x=>x.link===link)||!reachable(this.config,at,link.from))continue
        this.candidates.push(seed(link,previous,at))
        if(e.axis?.quiet&&!e.axis.signed&&!e.walking&&link.kind==='elevator'&&
          link.directionKnown&&!link.simulationOnly&&link.provenance!=='inferred'){
          const other=seed(link,previous,at)
          other.hold={still:0,depart:0,brake:0}
          this.candidates.push(other)
        }
        if(this.stride&&link.kind==='stairs'&&link.points.length===2&&
           link.directionKnown&&!link.simulationOnly&&link.provenance!=='inferred'){
          const other=seed(link,previous,at)
          if(other.path.length===1){
            other.calibration={raw:0,used:0,previous:null,factor:1}
            this.candidates.push(other)
          }
        }
      }
    }
    this.candidates=this.candidates.filter(c=>{
      if(at.floor!==c.link.from.floor||at.paid!==c.link.from.paid||
        (at.afterPaid!==undefined&&at.afterPaid!==at.paid&&!c.active))return false
      if(!c.entered&&(at.usable===false||flat(at.point,c.link.from.point)>1.2))return false
      if(!advance(c,e,packet.delta,stable,this.policy,this.config))return false
      c.entered ||= c.link.kind==='elevator'?c.active:c.along>=.5
      return true
    })
    if(this.candidates.some(c=>c.active))this.pending=true
    if(!this.pending)return {state:'plane'}
    if(!this.candidates.length){this.lost=true;return {state:'unknown'}}
    // The same stair under two stride hypotheses is one physical option.
    // Keep the unchanged trajectory if it is still compatible.
    const possible=this.candidates.filter(c=>c.compatible&&(!(c.calibration||c.hold)||
      !this.candidates.some(v=>v.link===c.link&&!v.calibration&&!v.hold&&v.compatible)))
    if(possible.length!==1||!possible[0].ready)return {state:'pending'}
    const link=possible[0].link
    if(link.kind==='elevator'&&this.candidates.some(c=>c!==possible[0]&&c.link.kind==='elevator'&&
       c.sign===possible[0].sign&&Math.abs(c.dy)>Math.abs(possible[0].dy)&&
       flat(c.link.from.point,link.from.point)<=1.2))return {state:'intermediate'}
    if(!this.diagnostic&&(link.simulationOnly||!link.directionKnown||link.provenance==='inferred'))
      return {state:'unsupported'}
    const end=this.config.support(link.to)
    if(!end.grounded||!end.roundTrip)return {state:'unsupported'}
    const correctionM=flat(possible[0].p,end.point)
    const resolvedConflict=!!(possible[0].classified&&possible[0].walking)
    const shortened=!!possible[0].calibration,shaftHold=!!possible[0].hold
    this.reset()
    return {state:'arrived',link,correctionM,resolvedConflict,shortened,shaftHold,end:{...link.to,point:end.point.slice()}}
  }
}
