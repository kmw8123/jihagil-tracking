import {Retrace} from '../retrace/model.mjs'
import {contact} from '../contact/model.mjs'

const sq=x=>x*x
const gaussian=x=>Math.exp(-.5*sq(x))
const axis=Math.PI/4
const residual=x=>x-axis*Math.round(x/axis)
const norm=v=>v.reduce((x,y)=>x+y,0)

export class Bearing {
  constructor({angle_rad:sigma}){
    if(!(sigma>0&&sigma<1))throw Error('angle prior')
    const rho=Math.exp(-.5/2)
    const n=41,b=Array.from({length:n},(_,i)=>sigma*3*(i/(n-1)*2-1))
    this.bias=b
    const normal=b.map(x=>gaussian(x/sigma))
    const scale=norm(normal)
    this.p=normal.map(x=>x/scale)
    this.kernel=b.map(x=>{
      const m=b.map(y=>gaussian((y-rho*x)/(sigma*Math.sqrt(1-rho*rho))))
      const a=norm(m)
      return m.map(v=>v/a)
    })
    this.width=sigma/4
  }
  update(delta){
    const d=Math.hypot(...delta)
    const alpha=Math.atan2(delta[1],delta[0])
    const n=this.bias.length
    const p=Array(n).fill(0)
    for(let i=0;i<n;i++){
      const row=this.kernel[i],mass=this.p[i]
      for(let j=0;j<n;j++)p[j]+=mass*row[j]
    }
    if(!d){this.p=p;return [0,0]}
    let a=0,b=0
    for(let j=0;j<n;j++){
      const theta=alpha-this.bias[j]
      const e=residual(theta)
      // Equal prior odds for walking along an axis and unconstrained motion.
      const along=.5*gaussian(e/this.width)/(this.width*Math.sqrt(2*Math.PI))
      const free=.5/axis
      a+=p[j]*(along*Math.cos(theta-e)+free*Math.cos(theta))
      b+=p[j]*(along*Math.sin(theta-e)+free*Math.sin(theta))
      p[j]*=along+free
    }
    const den=norm(p)
    this.p=p.map(x=>x/den)
    const dir=Math.atan2(b,a)
    return [d*Math.cos(dir),d*Math.sin(dir)]
  }
}

export function tracker(input){
  const t=new Retrace(input,contact)
  t.course=new Bearing(input.prior)
  return t
}
