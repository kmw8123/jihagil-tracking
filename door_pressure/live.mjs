// A research hypothesis only. No arrival coordinates or requested destination as inputs.
import {gap,levelCode} from '../station_system/tracking.mjs'
const stable=xs=>xs.length===5&&Math.max(...xs)-Math.min(...xs)<=.4
const mid=xs=>[...xs].sort((a,b)=>a-b)[2]
const reachable=(u,c)=>c.id===u.id&&u.floor===c.from.floor&&u.paid===c.paid&&
  gap(u.point,c.from.point)<=1.2&&c.approachable(u)
const rise=c=>c.to.point[1]-c.from.point[1]
const plausible=c=>rise(c)*(levelCode(c.to.floor)-levelCode(c.from.floor))>0

export class DoorPressure {
 constructor(links){
  this.links=links.filter(plausible)
  this.last=-Infinity
  this.sample=-Infinity
  this.clear()
 }
 clear(){
  this.history=[]
  this.base=null
  this.locked=[]
  this.alarm=0
  this.progress=0
  this.sign=0
  this.started=null
  this.peak=0
  return null
 }
 update(u,{ms,sensorMs,hPa,direction=0}){
  if(!Number.isSafeInteger(ms)||ms<0||ms<=this.last)throw RangeError('Clock must increase')
  if(ms-this.last!==500)this.clear()
  this.last=ms
  if(!Number.isSafeInteger(sensorMs)||sensorMs<0||sensorMs<=this.sample||sensorMs>ms||ms-sensorMs>500)
   return this.clear()
  this.sample=sensorMs
  if(!Number.isFinite(hPa)||hPa<250||hPa>1150||![-1,0,1].includes(direction))return this.clear()
  const y=-8434.5*Math.log(hPa/1000)
  if(!u||!Array.isArray(u.point)||!u.point.every(Number.isFinite))return this.clear()
  const choices=(this.locked.length?this.locked:this.links).filter(c=>reachable(u,c))
  if(!choices.length)return this.clear()
  const step=this.history.length?y-this.history.at(-1):0
  if(Math.abs(step)>2.5)return this.clear()
  this.locked=choices
  this.history.push(y)
  if(this.history.length>5)this.history.shift()
  if(this.base===null){
   if(direction)return this.clear()
   if(stable(this.history))this.base=mid(this.history)
   return null
  }
  const diff=y-this.base
  if(this.started===null){
   if(Math.abs(diff)<.4&&!direction){
    if(stable(this.history))this.base=mid(this.history)
    return null
   }
   this.started=ms
   this.sign=direction||Math.sign(diff)
  }
  if(ms-this.started>30000||(direction&&this.sign!==direction)||diff*this.sign<this.peak-.65)
   return this.clear()
  if(direction)this.alarm=direction
  this.peak=Math.max(this.peak,this.sign*diff)
  if(step*this.sign>.1)this.progress++
  if(!this.alarm||this.progress<3||!stable(this.history))return null
  const measured=mid(this.history)-this.base
  if(measured*this.alarm<1.5)return null
  const possible=choices.filter(c=>rise(c)*this.sign>0&&Math.abs(measured-rise(c))<=.9)
  if(possible.length!==1)return null
  const link=possible[0]
  this.clear()
  return {status:'candidate',direction:Math.sign(measured),floor:link.to.floor,
          point:link.to.point.slice(),station:u.id,measured,fieldVerified:false}
 }
}
