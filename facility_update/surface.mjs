// Replay in the application's 3D collision and fare engine. Each probe starts
// by resetting a private mover. No interpolation through a wall is allowed.
export const distance=(a,b)=>Math.hypot(a[0]-b[0],a[2]-b[2])
export const advance=(p,[dx,dz])=>[p[0]+dx,p[1],p[2]+dz]
export const shift=(p,dir,d)=>advance(p,dir.map(x=>x*d))
export const vector=(a,b)=>[b[0]-a[0],b[2]-a[2]]
export const norm=v=>Math.hypot(...v)
export const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]
export const turn=(a,b)=>a[0]*b[1]-a[1]*b[0]
export function surface(cfg){
  return function probe(start,path){
    let local
    try{local=cfg.probe(start)}catch{return null}
    let p=local.point,paid=local.paid(),crossings=0
    if(distance(p,start.point)>.05||Math.abs(p[1]-start.point[1])>.3||paid!==start.paid)return null
    const points=[]
    for(const b of path){
      const n=Math.ceil(distance(p,b)/.12)
      if(n>500)return null
      for(let j=n;j>0;j--){
        const goal=p.map((x,i)=>i===1?x:x+(b[i]-x)/j)
        const q=local.walk(p,goal,start.floor)
        if(!q||distance(q,goal)>.018||Math.abs(q[1]-p[1])>.27)return null
        p=q
        if(paid!==local.paid()){paid=local.paid();crossings++}
      }
      points.push(p.slice())
    }
    return {point:p.slice(),paid,crossings,points}
  }
}
export function signedLevel(f){
  return f==='G'?0:/^B\d+$/.test(f)?-Number(f.slice(1)):/^\d+F$/.test(f)?Number(f.slice(0,-1)):NaN
}
