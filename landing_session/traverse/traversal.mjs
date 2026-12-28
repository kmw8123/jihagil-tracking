import {Confirmation} from '../arrival/confirm.mjs'
import {exitUnit} from '../arrival/session.mjs'

const usable=l=>l.kind==='stairs'&&l.directionKnown&&!l.simulationOnly&&l.provenance!=='inferred'
const same=(a,b)=>a.floor===b.floor&&a.paid===b.paid&&Math.hypot(...a.point.map((x,i)=>x-b.point[i]))<.05
const solid=q=>q.grounded&&q.roundTrip
const pending={state:'pending'}
const unknown={state:'unknown'}
function approach(cfg,candidates){
  const c=candidates.find(q=>q.active&&q.entered&&q.walking&&q.path.length===1&&usable(q.link))
  if(!c||candidates.some(q=>q.link!==c.link)||!solid(cfg.support(c.link.to)))return null
  const {link,sign,run,y,dy,path,start}=c
  const back=cfg.links.some(l=>usable(l)&&same(l.from,link.to)&&same(l.to,link.from))
  return {link,sign,run,y,dy,axis:path[0],start,back,height:Math.abs(dy),peak:c.peak,
    progress:c.along,retreat:0,lateral:0,reverse:0,tail:[],heights:[]}
}
function together(a,b){return Math.hypot(a[0]-b[0],a[2]-b[2])}

// One ambiguity: a stable reading below the mapped landing can mean either
// a stop before the last step or an erroneous height. Treat stopping as
// insufficient evidence and wait for observable motion in either direction.
export class Traversal{
  constructor(cfg,opts){
    this.cfg=cfg;this.opts=opts;this.model=new Confirmation(cfg,opts)
    this.clock=0;this.trace=null;this.failed=false
  }
  get candidates(){return this.model.candidates}
  reset(result){
    this.trace=null
    this.model=new Confirmation(this.cfg,this.opts)
    this.model.main.last=this.clock
    return result
  }
  abort(){
    this.trace=null;this.failed=true
    return unknown
  }
  step(at,p,e){
    this.clock+=.5
    if(e.seconds!==this.clock||p.ms!==e.seconds*1000||!e.updated)throw Error('Broken traverse clock')
    if(this.failed)return unknown
    const d=this.model
    const a=this.trace
    const fresh=p.motion!=='missing'&&e.pressureReady&&Number.isFinite(e.heightM)&&
      Number.isFinite(e.baseSeconds)&&Number.isFinite(e.pressureSeconds)&&
      e.pressureSeconds<=e.seconds&&e.pressureSeconds>e.seconds-.5&&
      (!a||(a.time<e.pressureSeconds&&a.base===e.baseSeconds))
    const r=a?.held?pending:d.step(at,p,e)
    if(!a){
      if(r.state==='pending'&&fresh){
        const start=approach(this.cfg,d.candidates)
        if(start)this.trace={...start,base:e.baseSeconds,time:e.pressureSeconds}
      }
      return r
    }
    const {link,sign,axis}=a
    if(!fresh||e.seconds-a.start>75||at.floor!==link.from.floor||at.paid!==link.from.paid||
       at.afterPaid!==undefined&&at.afterPaid!==at.paid||
       !p.delta.every(Number.isFinite)||Math.hypot(...p.delta)>1.5||
       d.candidates.some(c=>c.link!==link))return this.abort()
    a.time=e.pressureSeconds
    const h=sign*(e.heightM-a.y)
    if(h<-.65||h>a.height+1.6)return this.abort()
    const along=p.delta[0]*axis.x+p.delta[1]*axis.z
    const cross=p.delta[0]*axis.z-p.delta[1]*axis.x
    const moving=p.motion==='moving'&&e.axis?.quiet===false
    a.peak=Math.max(a.peak,h)
    for(const c of d.candidates)a.progress=Math.max(a.progress,c.along)
    const prev=a.heights.at(-1)
    a.heights.push(h)
    if(a.heights.length>5)a.heights.shift()
    const spread=Math.max(...a.heights)-Math.min(...a.heights)
    const stable=a.heights.length===5&&spread<=.35&&Math.abs(a.heights[0]-h)<=.12&&
       Math.abs(a.heights[2]-h)<=.12
    if(r.state==='arrived'){
      if(r.link!==link)return this.abort()
      if(a.height-h<=Math.max(.12,spread)){this.trace=null;return r}
      a.held=r
    }
    if(r.state==='plane'||r.state==='unsupported'){this.trace=null;return r}
    // Require several steps along the reverse axis AND pressure unwinding.
    // Gyro/IMU turn alone cannot establish a return. No floor was committed.
    if(moving&&along<0&&h<prev&&a.peak-h>.12){
      a.retreat-=along
      a.lateral+=cross
      if(e.walking&&e.direction===-sign)a.reverse++
    }else if(moving&&along>.08&&a.reverse)return this.abort()
    if(a.reverse>=3&&a.back&&a.peak>=1.5&&a.retreat>=.65*a.progress&&
       Math.abs(a.lateral)<=1.35&&stable&&Math.abs(h)<=.12){
      const q=this.cfg.support(link.from)
      if(!solid(q))return this.abort()
      return this.reset({state:'returned',end:{...link.from,point:q.point.slice()}})
    }
    if(!a.held)return r
    if(a.peak-h>.35||a.retreat>0){a.tail=[];return pending}
    // Hold the earlier estimate until fresh motion beyond the approach
    // radius can be walked on the destination floor without crossing a gate.
    if(!stable||!moving||along<-.08){a.tail=[];return pending}
    a.tail.push(p.delta.slice())
    const end=a.held.end
    const u=exitUnit(this.cfg.key,end,this.cfg,a.tail)
    if(!u||a.tail.length>10)return this.abort()
    if(!e.walking||together(u.point,end.point)<1.2)return pending
    return this.reset({...a.held,recoveredEnd:true,tail:a.tail,walkConfirmed:true})
  }
}
