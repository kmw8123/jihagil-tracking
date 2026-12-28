import {Landing} from '../landing.mjs'

const project=(d,a)=>d[0]*a.x+d[1]*a.z
const dist=(p,q)=>Math.hypot(p[0]-q[0],p[2]-q[2])
const only=(d,link)=>d.candidates.length>0&&d.candidates.every(c=>c.link===link)

// Branch at a live, physically reached endpoint. Both copies continue to use
// Landing's pressure clock, floor checks, conflict handling and surface checks.
function fork(d,packet,e){
  if(!d.pending||d.lost||!e.walking||!e.pressureReady)return null
  const c=d.candidates.find(c=>!c.calibration)
  if(!c||!only(d,c.link)||!c.active||!c.walking||!c.entered||c.path.length!==1)return null
  const link=c.link
  if(link.kind!=='stairs'||link.provenance==='inferred'||link.simulationOnly||!link.directionKnown)return null
  const axis=c.path[0],left=c.run-c.along
  if(left>1.2||dist(c.p,link.to.point)>1.2||c.along<c.run*.65||
     project(packet.delta,axis)<=left||c.sign*(e.heightM-c.y)<.5*Math.abs(c.dy))return null
  const detector=new Landing(d.config,{policy:d.policy,stride:false})
  // Path and link are read-only. Do not share mutable hypothesis state.
  const copy={...c,p:c.p.slice(),settle:c.settle.slice()}
  Object.assign(detector,{last:d.last,time:d.time,base:d.base,previous:{...d.previous},
    pending:true,recent:d.recent.slice(),candidates:[copy]})
  return {detector,axis,copy,link,since:e.seconds,excess:0,tail:[],released:false}
}

function advance(b,at,packet,e){
  const {copy:c,axis,detector}=b
  const delta=packet.delta
  const h=c.sign*(e.heightM-c.y),gap=Math.abs(c.dy)-h
  const forward=project(delta,axis)
  if(!e.pressureReady||!Number.isFinite(gap)||packet.motion==='missing'||e.baseSeconds!==detector.base||
    (at.afterPaid!==undefined&&at.afterPaid!==at.paid)||e.seconds-b.since>5||
    forward<-.08||Math.hypot(...delta)>1.5||gap<-.65||c.peak-h>.35)return null
  const left=Math.max(0,c.run-c.along)
  const taken=Math.min(left,Math.max(forward,0))
  const rest=[delta[0]-taken*axis.x,delta[1]-taken*axis.z]
  const side=Math.abs(delta[0]*axis.z-delta[1]*axis.x)
  if(side>.15&&Math.abs(gap)>.35)return null
  b.excess+=Math.hypot(...rest)
  if(b.excess>Math.min(5,.6*c.run))return null
  const onLevel=Math.abs(gap)<=.35
  if(onLevel&&b.last!=null&&Math.abs(h-b.last)<=.12){
    b.tail.push(rest)
    if(b.tail.length>2)b.tail.shift()
  }else b.tail=[]
  b.last=onLevel?h:null
  // A device that turns away while still ascending cannot be held on the stair.
  // For small heading noise retain the lateral movement until the level is near.
  const used=onLevel?[taken*axis.x,taken*axis.z]:
    [delta[0]-(forward-taken)*axis.x,delta[1]-(forward-taken)*axis.z]
  const r=detector.step(at,{...packet,delta:used},e)
  if(r.state==='pending'&&only(detector,c.link))return r
  if(r.state!=='arrived'||r.link!==c.link||!onLevel||!c.walking||b.tail.length!==2)return null
  return {...r,recoveredEnd:true,tail:b.tail}
}

export class Arrival{
  constructor(config,opts){
    this.main=new Landing(config,opts)
    this.branch=null
    this.attempted=false
    this.attempts=0
  }
  get candidates(){return this.main.candidates}
  step(at,packet,e){
    const d=this.main
    if(!this.attempted){
      this.branch=fork(d,packet,e)
      if(this.branch){this.attempts++;this.attempted=true}
    }
    const b=this.branch
    const prior=b&&!d.lost?d.candidates.map(c=>({c,travel:c.travel})):[]
    const r=d.step(at,packet,e)
    if(!b||!['pending','unknown'].includes(r.state)){
      this.branch=null
      if(r.state==='arrived'||r.state==='plane')this.attempted=false
      return r
    }
    if(r.state==='unknown'&&!b.released){
      // An absent pressure sample, a clock failure, and an unsupported link
      // cannot be rescued. Require all previous paths to have walked off the end.
      b.released=prior.length>0&&prior.every(({c,travel})=>{
        const to=b.link.to.point
        return c.link===b.link&&c.travel>travel&&project([c.p[0]-to[0],c.p[2]-to[2]],b.axis)>1.35
      })
      if(!b.released){this.branch=null;return r}
    }
    const q=advance(b,at,packet,e)
    if(!q){this.branch=null;return r}
    if(q.state==='arrived'){
      this.branch=null
      if(!b.released)return r
      this.attempted=false
      b.detector.stride=d.stride
      this.main=b.detector
      return q
    }
    return b.released?q:r
  }
}
