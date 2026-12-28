import {ShortGap} from '../short_gap/model.mjs'
import {norm} from '../surface.mjs'

export class ProjectedError {
  constructor(prior){
    this.a=prior.angle_rad
    this.k=prior.speed_log
    this.rho=Math.exp(-.5/2)
    this.reset()
  }
  reset(){
    this.xx=this.xz=this.zz=0
    this.x=this.z=this.travel=0
  }
  advance(d){
    const [x,z]=d
    this.x*=this.rho;this.z*=this.rho
    this.xx+=x*x+2*x*this.x
    this.xz+=x*z+x*this.z+z*this.x
    this.zz+=z*z+2*z*this.z
    this.x+=x;this.z+=z
    this.travel+=norm(d)
  }
  variance(axis){
    const length=norm(axis)
    if(!length)return Infinity
    const [x,z]=axis.map(v=>v/length)
    const along=x*x*this.xx+2*x*z*this.xz+z*z*this.zz
    const across=z*z*this.xx-2*x*z*this.xz+x*x*this.zz
    return Math.max(0,this.k*this.k*along+this.a*this.a*across)
  }
  margin(axis){
    if(!axis)return Infinity
    return Math.max(1,2.5*this.k*Math.sqrt(2*this.travel),1.645*Math.sqrt(this.variance(axis)))
  }
}
export class FareGuard extends ShortGap{
  constructor(input){
    super(input,true)
    const v=this.v,old=v.step
    const c=new ProjectedError(input.prior)
    v.step=(row,s)=>{
      c.advance(s.delta)
      if(row.event?.kind==='gate'){
        const link=row.event
        v.wait.push({link,margin:c.margin(link.from.axis)})
        row={...row,event:null}
      }
      const out=old(row,s)
      if(out.event)c.reset()
      return out
    }
  }
}
export const guarded=x=>new FareGuard(x)
