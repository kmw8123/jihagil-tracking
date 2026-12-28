import {LiftAnchor} from '../lift_anchor/model.mjs'
const fork=t=>Object.assign(Object.create(Object.getPrototypeOf(t)),t,{h:t.h.slice(),beam:t.beam.slice()})
export class Checkpoint extends LiftAnchor{
  constructor(input){
    super(input)
    this.saved=[]
    this.longAttempts=0;this.longSuccess=0
    const filter=this.course
    this.course={update:d=>this.used=filter.update(d)}
  }
  recover(){
    const before=this.stats.multi
    const result=super.recover()
    if(result||this.v.wait.length||before!==this.stats.multi)return result
    if(this.history.length>=this.saved.length+1||!this.saved.length)return
    const h=this.history
    const ext=[...this.saved,h.at(-1)]
    if(ext[0].before.events!==this.t.events)return
    this.history=ext
    this.longAttempts++
    try {
      const found=super.recover()
      if(found)this.longSuccess++
      return found
    }finally{this.history=h}
  }
  step(s){
    const t=this.t,waiting=this.v.wait.length
    const before=t.beam.length?fork(t):null
    const r=super.step(s)
    if(!before||this.t.events!==before.events||waiting||r.event||this.v.wait.length||
       !this.t.beam.length||!(s.pressure>250&&s.pressure<1150)){
      this.saved=[]
    }else{
      this.saved.push({before,raw:r,s:{ms:s.ms,pressure:s.pressure,delta:this.used.slice()}})
      if(this.saved.length>15)this.saved.shift()
    }
    return r
  }
}
export const tracker=x=>new Checkpoint(x)
