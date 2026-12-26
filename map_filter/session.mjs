import {Pace} from '../stride_bridge/live.mjs'
import {InputStream} from '../imu_bridge/input.mjs'
import {ParticleTracker} from './particles.mjs'

// The tracker never sees the full walk, target, reference schedule or next fix.
export class MotionInput{
 constructor(model,heading){
    this.input=new InputStream(heading)
    this.pace=new Pace(model)
 }
 step(tick){
    const {x,ok,heading}=this.input.step(tick)
    const {speed,status}=this.pace.step(x,ok)
    return {ms:tick.seconds*1000,status,speed,heading,
      dx:ok?.25*speed*Math.cos(heading):null,dz:ok?.25*speed*Math.sin(heading):null}
 }
}
export class Session{
 constructor({model,heading,adapter,seed,resample}){
    this.sensor=new MotionInput(model,heading)
    this.map=new ParticleTracker(adapter,{seed,resample})
 }
 step(tick){
    const {ms,dx,dz}=this.sensor.step(tick)
    return this.map.push(ms,dx,dz)
 }
}
