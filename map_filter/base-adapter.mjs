// For bounded eight-second fixture runs. Clone only through the original
// movement API, never by snapping another avatar to the candidate coordinates.
import {levelCode,gap} from '../station_system/tracking.mjs'
const check=(ok,why)=>{if(!ok)throw Error(why)}
export function shortSurface(make){
 const displayUnit=make()
 const owners=new WeakMap()
 let index=0,visible=null,frames=0,clones=0
 function state(unit,history=null){
   const level=levelCode(unit.floor)
   check(unit.id===displayUnit.id&&Number.isInteger(level)&&unit.point.every(Number.isFinite),'Surface')
   // A local handle, not a map coordinate or a station cell ID.
   const s={cell:index++,point:[...unit.point],level,paid:unit.paid,transferred:false}
   if(history)owners.set(s,{unit,history})
   return s
 }
 function same(s,w){
   return s.level===levelCode(w.floor)&&s.paid===w.paid&&
     s.point.every((x,i)=>Math.abs(x-w.point[i])<1e-6)
 }
 function start(){
   check(!visible,'Already started')
   visible=state(displayUnit)
   const other=make()
   check(same(visible,other),'Inconsistent origin')
   owners.set(visible,{unit:other,history:[]})
   return visible
 }
 function advance(parent,dx,dz){
   const saved=owners.get(parent)
   check(saved&&saved.history.length<32,'Only short fixture walks')
   let unit=saved.unit
   if(!unit){
     unit=make()
     for(const [x,z] of saved.history)unit.move(x,z)
     clones++
   }
   saved.unit=null
   check(same(parent,unit),'Lost historical state')
   unit.move(dx,dz)
   check(gap(parent.point,unit.point)<=.75001,'Particle speed')
   return state(unit,[...saved.history,[dx,dz]])
 }
 function display(from,to,dx,dz){
   check(++frames<=32&&from===visible&&same(from,displayUnit),'Visible state')
   const d=Math.hypot(dx,dz)
   if(d>=.03&&from.level===to.level&&from.paid===to.paid){
     const x=to.point[0]-from.point[0]-dx,z=to.point[2]-from.point[2]-dz
     const k=Math.min(1,Math.min(.15,.35*d)/Math.max(1e-8,Math.hypot(x,z)))
     dx+=x*k;dz+=z*k
   }
   const scale=Math.min(1,.75/Math.max(1e-8,Math.hypot(dx,dz)))
   if(d>0)displayUnit.move(dx*scale,dz*scale)
   visible=state(displayUnit)
   check(gap(from.point,visible.point)<=.75001&&(d>0||same(from,displayUnit)),'Display speed')
   return visible
 }
 return {start,advance,display,get clones(){return clones}}
}
