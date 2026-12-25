// Causal estimator for 500 ms inputs. No evaluator or planned route imports.
import {Forecast} from '../height_guard/forecast.mjs'
import {registered} from '../tread_link/live.mjs'
import {levelCode} from '../station_system/tracking.mjs'
import {trace} from '../surface_height/offset.mjs'

const dirs=[[1,0],[-1,0],[0,1],[0,-1]]
const span=(p,xy)=>Math.hypot(xy[0]-p[0],xy[1]-p[2])
function level(app,m,i) {
 const p=m.xyz(i)
 return levelCode(app.stationFloorLabel(m.data.station,m.floor(i),p[1],p[2]))
}

// Do not commit the last few centimetres of a noisy approach to a directed
// lane. Once inside a one-way run all its normal restrictions still apply.
export function reversiblePrefix(m,start,steps,xy,velocity=null) {
 let i=start
 for(let k=0;k<steps.length;k++){
   const j=steps[k],a=m.cells[4*j]-m.cells[4*i],b=m.cells[4*j+1]-m.cells[4*i+1]
   const reverse=a?(a>0?1:0):(b>0?3:2)
   if(m.wrongWay?.[4*j+reverse]&&m.step(j,-a,-b)!==i&&!m.wrongWay.subarray(4*i,4*i+4).some(Boolean)){
     const [x,,z]=m.xyz(j)
     const through=(xy[0]-x)*a+(xy[1]-z)*b
     const aligned=!velocity||a*velocity[0]+b*velocity[1]>=.85*Math.hypot(...velocity)
     if(aligned&&Math.abs(m.cells[4*i+2]-m.cells[4*start+2])<=50&&through<1.5*m.pitch&&span(m.xyz(i),xy)<1.0)return k
   }
   i=j
 }
 return steps.length
}

// New local alternatives keep their fare state, require a direct return
// edge, and cannot enter a manual connector or a new physical level.
function simple(m,app,start,steps){
 let i=start
 const f=level(app,m,i)
 if(!Number.isInteger(f))return false
 for(const j of steps){
   if(j<0||m.blockers.has(j)||m.manualRun?.[j]||!registered(m,i,j))return false
   const a=m.cells[4*j]-m.cells[4*i],b=m.cells[4*j+1]-m.cells[4*i+1]
   const lane=a?(a>0?0:1):(b>0?2:3)
   if(m.fare?.[4*i+lane]||m.fare?.[4*j+(lane^1)]||Math.abs(a)+Math.abs(b)!==1||
      m.step(i,a,b)!==j||m.step(j,-a,-b)!==i||level(app,m,j)!==f)return false
   i=j
 }
 return true
}

export class Approach extends Forecast{
 held=0
 release(){
  this.rescue=[];this.trail=[]
  this.cooldown=0;this.after=0;this.conflict=0
 }
 plan(f,budget){
  const steps=super.plan(f,budget)
  // A diagonal escalator's raster can contain many consecutive
  // one-way entries. Never treat an ongoing climb as a new approach.
  if(this.flat.slice(-4).some(v=>Math.abs(v.p-this.surface.point[1])>.05))return steps
  const count=reversiblePrefix(this.map,this.cell,steps,this.xy,this.velocity)
  if(count===steps.length)return steps
  this.release()
  this.held++
  return steps.slice(0,count)
 }
}

export class Recovery extends Approach{
 small=0;local=0
 plan(f,budget){
   const prior=this.held
   const steps=super.plan(f,budget)
   if(steps.length||!budget||this.held!==prior||this.unknown||this.trail.length||this.rescue.length)return steps
   const m=this.map,p=this.surface.point,d=span(p,this.xy),[a,b]=this.velocity
   const speed=Math.hypot(a,b)
   // Current short displacement is observed even when fused absolute XY
   // was pulled back inside the rounding interval of the previous cell.
   if(d<=m.pitch&&speed>=.7*m.pitch&&speed<1.5*m.pitch){
     const [x,z]=dirs.find(([u,v])=>a*u+b*v>=.88*speed)??[]
     if(x===undefined)return steps
     const projection=(this.xy[0]-p[0])*x+(this.xy[1]-p[2])*z
     const j=m.step(this.cell,x,z)
     if(projection>=.22*m.pitch&&simple(m,this.app,this.cell,[j])&&Math.abs(m.xyz(j)[1]-p[1])<=.04){
        this.small++
        return [j]
     }
   }
   // A short path round a corner may start away from the observation.
   // Re-plan from scratch every tick. Never queue the result as rescue.
   if(d>=.45&&d<=3.5&&speed>.18){
     const path=trace(m,this.cell,this.xy,this.altitude,true)
     if(!path.length||path.length*m.pitch>d+2.4)return steps
     const target=m.xyz(path.at(-1))
     if(span(target,this.xy)>Math.min(d-.28,.65)||!simple(m,this.app,this.cell,path))return steps
     this.local++
     return path.slice(0,budget)
   }
   return steps
 }
}
