// A hint during a visit, never permission to advance a floor. One object per anchor.
export class StairAgreement {
 constructor(station,projector) {
    if(!station || typeof projector?.push!=='function')throw RangeError('Anchor required')
    this.id=station
    this.projector=projector
    this.last=0
    this.latest=-1
    this.visit=null
    this.lost=false
 }
 push({station,ms,dx,dz,scores=null,observedMs=null}) {
    if(this.lost || station!==this.id || !Number.isSafeInteger(ms) || ms<=this.last)
        throw RangeError('Station or clock')
    if(ms-this.last>750 || !Number.isFinite(dx)||!Number.isFinite(dz)){
        this.lost=true
        this.visit=null
        return {status:'missing'}
    }
    if(scores!==null && (!Array.isArray(scores)||scores.length!==3||
       !scores.every(t=>Number.isFinite(t)&&t>=0&&t<=1)||
       Math.abs(scores[0]+scores[1]+scores[2]-1)>1e-6||
       !Number.isSafeInteger(observedMs)||observedMs>ms||observedMs<0))
        throw RangeError('Score or clock')
    const outOfOrder=scores!==null&&observedMs<=this.latest
    if(scores!==null)this.latest=Math.max(observedMs,this.latest)
    this.last=ms
    const steps=this.projector.push(ms,dx,dz)
    if(!steps.length)throw RangeError('Empty projection')
    for(const m of steps) {
      if(!['inside','candidate'].includes(m.stage)){
         this.visit=null
         continue
      }
      if(!Number.isInteger(m.flight)||!['up','down'].includes(m.direction))throw RangeError('Projection')
      const prev=this.visit
      if(!prev||prev.flight!==m.flight||prev.direction!==m.direction){
         this.visit={flight:m.flight,direction:m.direction,since:ms,entered:false,sent:false,
                     previous:null,blocked:false}
      }
      if(m.stage==='inside'&&m.entered===true)this.visit.entered=true
    }
    const visit=this.visit
    const stage=steps.at(-1).stage
    if(!visit)return {status:stage==='hold'?'missing':'flat'}
    if(visit.sent)return {status:'acknowledged'}
    if(visit.blocked)return {status:'conflict'}
    if(!scores)return {status:'waiting'}
    if(ms-observedMs>500 || observedMs<visit.since || outOfOrder){
       visit.previous=null
       return {status:'stale'}
    }
    const dir=scores[1]>=.55?'up':scores[2]>=.55?'down':null
    const prev=visit.previous
    visit.previous={ms:observedMs,dir}
    if(!dir||!prev||prev.dir!==dir||observedMs-prev.ms!==500||!visit.entered||stage!=='inside')
        return {status:'waiting'}
    if(visit.direction!==dir){
       visit.blocked=true
       return {status:'conflict'}
    }
    visit.sent=true
    return {status:'hint',direction:dir,flight:visit.flight}
 }
}
