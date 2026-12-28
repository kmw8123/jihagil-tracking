// Test data only. No facility id, completed-trip length or labelled stage
// is transmitted to the estimator. Test labels are used for scoring only.
import {distance,shift,vector,dot,norm} from './surface.mjs'
function runway(end,axis,sign,probe){
  if(!axis)return {point:end.point.slice(),length:0}
  for(const length of [12,8,5,3,1.5]){
    const p=shift(end.point,axis,sign*length)
    const q=probe(end,[p,end.point])
    if(q&&q.crossings===0&&Math.abs(q.points[0][1]-end.point[1])<.2)
      return {point:q.points[0],length}
  }
  return {point:end.point.slice(),length:0}
}
function frames(origin){
  const list=[{...origin,point:origin.point.slice(),h:0,step:[0,0]}]
  function leg(p,h,level,n,category){
    const prev=list.at(-1)
    const delta=vector(prev.point,p).map(x=>x/n)
    for(let j=1;j<=n;j++)list.push({step:delta,
      point:p.map((x,i)=>prev.point[i]+(x-prev.point[i])*j/n),
      floor:level,h:prev.h+(h-prev.h)*j/n,category})
  }
  function flat(p,category='flat'){
    const old=list.at(-1),d=distance(p,old.point)
    if(d>.0001)leg(p,old.h,old.floor,Math.ceil(d/.65),category)
  }
  function rest(n){
    const old=list.at(-1)
    leg(old.point,old.h,old.floor,n,'stop')
  }
  rest(6)
  return {list,leg,flat,rest}
}
function make(link,origin,category,produce){
  const f=frames(origin)
  const metadata=produce(f)
  f.rest(8)
  return {link,origin,category,truth:f.list,...metadata}
}
export function* scenes(map,probe){
  for(const link of map.links){
    const {from:a,to:b,kind}=link
    const gate=kind==='gate',lift=kind==='elevator'
    const dir=a.axis??[1,0]
    const left=runway(a,dir,-1,probe)
    const right=runway(b,b.axis??dir,1,probe)
    const origin={point:left.point,floor:a.floor,paid:a.paid}
    const h=b.point[1]-a.point[1]
    const times=Math.max(6,Math.ceil(Math.max(Math.abs(h)/(lift?.55:.22),distance(a.point,b.point)/.55)))
    if(gate){
      const test=probe(origin,[a.point,link.center,b.point,right.point])
      if(!test||test.crossings!==1||test.paid!==b.paid){
        yield {link,category:'gate',excluded:'complete-axis-unavailable'};continue
      }
      yield make(link,origin,'gate',({flat,list})=>{
        flat(a.point);flat(link.center)
        const crossed=list.length
        flat(b.point);flat(right.point)
        return {crossed,settled:crossed}
      })
      if(left.length>0){
        yield make(link,origin,'approachBack',({flat,list,rest})=>{
          flat(a.point);rest(2);flat(left.point)
          return {negative:true,settled:list.length-1}
        })
      }
      const normal=[-dir[1],dir[0]]
      for(const sign of [1,-1]){
        const p=shift(a.point,dir,-1.5)
        const q=shift(p,normal,sign*4)
        const test=probe(a,[p,q,p])
        if(!test||test.crossings)continue
        yield make(link,{...a,point:test.points[0]},'parallel',({flat,list})=>{
          flat(test.points[1]);return {negative:true,settled:list.length-1}
        })
        break
      }
    }else{
      yield make(link,origin,kind,({flat,leg,list,rest})=>{
        flat(a.point)
        leg(b.point,h,b.floor,times,kind)
        const crossed=list.length-1
        rest(5);flat(right.point)
        return {crossed,settled:crossed}
      })
      if(!lift)yield make(link,origin,'partial',({flat,leg,list,rest})=>{
        flat(a.point)
        const mid=a.point.map((x,i)=>x+.72*(b.point[i]-x))
        const n=Math.ceil(times*.72)
        leg(mid,h*.72,a.floor,n,kind)
        rest(6);leg(a.point,0,a.floor,n,kind)
        flat(left.point)
        return {negative:true,settled:list.length-1}
      })
    }
  }
}
export const profiles={
 clean:[1,0],left:[.9,-.23],right:[1.12,.23],long:[1.18,-.36],short:[.82,.36],outage:[1,.15],flatPressure:[1,0]
}
export function signal(scene,profile){
  const [scale,theta]=profiles[profile]
  const c=scale*Math.cos(theta),s=scale*Math.sin(theta)
  return scene.truth.map(({step:[x,z],h},i)=>{
    const missing=profile==='outage'&&i%16>=12
    const height=profile==='flatPressure'?0:h+(profile==='clean'?0:.04*Math.sin(.5*i))
    return {ms:i*500,delta:[c*x-s*z,c*z+s*x],pressure:missing?null:1000*Math.exp(-height/8434.5)}
  })
}
