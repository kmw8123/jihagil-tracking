// A start point and a heading are required. No destination or route parameters.
import {InputStream} from './input.mjs'
import {Pace} from '../stride_bridge/live.mjs'
import {Forecast} from '../height_guard/forecast.mjs'
import {MapDisplay,levelCode,gap} from '../station_system/tracking.mjs'

const valid=Number.isFinite
export class Displacement {
 constructor(model,heading){
   this.stream=new InputStream(heading)
   this.pace=new Pace(model)
   this.half=null
 }
 step(batch){
   const {seconds,pressure=[]}=batch
   const lower=this.stream.k?this.stream.k*.25:-1
   let prev=lower
   if(!Array.isArray(pressure))throw new RangeError('Invalid pressure batch')
   for(const pair of pressure){
     if(!Array.isArray(pair)||pair.length!==2||!pair.every(valid)||
       pair[0]<0||pair[0]<=lower||pair[0]<prev||pair[0]>seconds||pair[1]<250||pair[1]>1150)
         throw new RangeError('Expected fresh hPa readings with elapsed seconds')
     prev=pair[0]
   }
   const {x,ok,heading}=this.stream.step(batch)
   const {speed,status}=this.pace.step(x,ok)
   const dx=ok?.25*speed*Math.cos(heading):0,dz=ok?.25*speed*Math.sin(heading):0
   const last=pressure.at(-1)?.slice()??null
   if(!this.half){
     this.half={dx,dz,ok,last}
     return null
   }
   const first=this.half
   this.half=null
   const ms=seconds*1000,good=first.ok&&ok
   const baro=good?(last??first.last):null
   const delta=good?[first.dx+dx,first.dz+dz]:[0,0]
   const moving=good&&(first.dx!==0||first.dz!==0||status==='moving')
   return {ms,sensorMs:good?ms:null,delta,
     pressureMs:baro?Math.floor(baro[0]*1000):null,pressure:baro?baro[1]:null,
     motion:!good?'missing':moving?'moving':'stopped'}
 }
}

export class WalkSession {
 constructor({pace,heading,unit,weights,app=null,map=null}){
   if(!unit?.id||!Number.isInteger(levelCode(unit.floor))||unit.point.length!==3||
     !unit.point.every(valid))throw new RangeError('Known, grounded origin required')
   this.sensor=new Displacement(pace,heading)
   this.unit=unit
   this.station=unit.id
   this.xy=[unit.point[0],unit.point[2]]
   this.height=!!map
   this.tracker=map?new Forecast(weights,unit,500,app,map):new MapDisplay(weights,unit,500)
 }
 step(batch){
   if(batch.station!==this.station||batch.floor!==undefined||batch.xy!==undefined||
     batch.target!==undefined||batch.reference!==undefined||batch.route!==undefined)
      throw new RangeError('Wrong station or unexpected navigation input')
   const packet=this.sensor.step(batch)
   if(!packet)return null
   const {ms,sensorMs,delta,motion}=packet
   const before=this.unit.point.slice(),oldPaid=this.unit.paid
   const xy=this.xy=[this.xy[0]+delta[0],this.xy[1]+delta[1]]
   let out
   if(this.height){
     out=this.tracker.step({station:this.station,xy,...packet})
   }else{
     const f=levelCode(this.unit.floor),tick=this.tracker.index
     const base=motion==='stopped'?[before[0],before[2],f]:[...xy,f]
     out=this.tracker.step({station:this.station,ms,sensorMs,base,delta,
       reference:f,grid:tick%2?null:{tick,candidates:[]}})
   }
   const step=gap(before,this.unit.point)
   if(!valid(step)||step>1.50001||(motion!=='moving'&&(step>.00001||this.unit.paid!==oldPaid))||
      (motion==='missing'&&out.status!=='missing'))throw Error('Invalid movement or lost data advanced pose')
   return {...out,motion,step,fieldVerified:false}
 }
}
