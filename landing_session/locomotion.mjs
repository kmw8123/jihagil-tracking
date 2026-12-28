// Independent of heading, floor, barometry, device, destination and station.
import {Magnitudes} from '../lift_causal/inertial.mjs'
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length
function sd(a){
  const mu=mean(a)
  return Math.sqrt(mean(a.map(v=>(v-mu)**2)))
}
export function features(rows){
  if(rows.length!==16||rows.some(r=>!r||r.length!==4||!r.every(Number.isFinite)))return null
  const [median,spread,avg,noise]=[0,1,2,3].map(i=>rows.map(r=>r[i]))
  const change=median.slice(1).map((x,i)=>Math.abs(x-median[i]))
  return [sd(median),sd(avg),mean(change),sd(change),mean(spread),mean(noise),
     sd(noise),Math.min(...noise),Math.min(...spread),mean(noise.map(x=>+(x>.3))),
     mean(spread.map(x=>+(x>.8))),mean(change.map(x=>+(x>.4)))].map(x=>Math.log1p(Math.min(25,Math.max(0,x))))
}
export class Locomotion{
  constructor(model){
    if(model?.version!==1||!Array.isArray(model.weights)||model.weights.length!==12||
        !model.weights.every(Number.isFinite)||!Number.isFinite(model.intercept))
      throw Error('Invalid walking model')
    this.weights=model.weights.slice()
    this.offset=model.intercept
    this.raw=new Magnitudes()
    this.history=[]
    this.bins=this.high=0
    this.active=false
    this.updated=-1
  }
  bin(row){
    this.history.push(row)
    if(this.history.length>16)this.history.shift()
    this.bins++
    if(!row){this.high=0;this.active=false}
    if(this.bins<16||this.bins%2)return null
    const x=features(this.history)
    if(!x){this.high=0;this.active=false;return {valid:false,active:false}}
    const z=x.reduce((v,a,k)=>v+a*this.weights[k],this.offset)
    this.high=z>=Math.log(4)?this.high+1:0
    this.active=this.high>=3
    return {valid:true,active:this.active}
  }
  update({seconds,accel}){
    if(!Number.isFinite(seconds)||!Array.isArray(accel))throw Error('Clock or accelerometer missing')
    for(const a of accel){
      if(a[0]>seconds)throw Error('Future input')
      this.raw.push(a,(now,row)=>{
        if(this.bin(row))this.updated=now
      })
    }
    return this.active&&seconds-this.updated<=.5&&seconds-this.raw.last<.2
  }
}
