// A probe must own a disposable mover. It never touches the active avatar.
const distance=(a,b)=>Math.hypot(a[0]-b[0],a[2]-b[2])
const xyz=p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite)
const bad=end=>({grounded:false,point:null,roundTrip:false,axial:end.axis?false:null,
  directions:0,offsetM:null,heightM:null})

function check(end,reset,move){
  if(!xyz(end.point))return bad(end)
  const start=reset()
  if(!start||!xyz(start)||distance(start,end.point)>.650001||Math.abs(start[1]-end.point[1])>.350001)
    return bad(end)
  function straight(dx,dz){
    let p=reset()
    if(!p||distance(p,start)>.001||Math.abs(p[1]-start[1])>.001)return false
    for(let i=1;i<=30;i++){
      const d=(15-Math.abs(15-i))*.10
      const target=[start[0]+dx*d,p[1],start[2]+dz*d]
      const q=move(p,target[0]-p[0],target[2]-p[2])
      if(!q||!xyz(q)||distance(q,target)>.025001||distance(q,p)>.125001||
        Math.abs(q[1]-p[1])>.300001)return false
      p=q
    }
    return distance(start,p)<=.025001&&Math.abs(start[1]-p[1])<=.120001
  }
  let directions=0
  for(let k=0;k<16;k++){
    const angle=k*Math.PI/8
    if(straight(Math.cos(angle),Math.sin(angle)))directions++
  }
  const sign=end.side==='from'?-1:1
  const axial=end.axis?straight(sign*end.axis[0],sign*end.axis[1]):null
  const point=reset()
  if(!point||distance(point,start)>.001||Math.abs(point[1]-start[1])>.001)return bad(end)
  return {grounded:true,point:point.slice(),roundTrip:directions>0||axial===true,
    axial,directions,offsetM:distance(point,end.point),heightM:Math.abs(point[1]-end.point[1])}
}

export function interchangeSupport(engine,end){
  const {point,floor,paid}=end
  function move(p,dx,dz){
    const w=engine.walk({p:p.slice(),floor,paid,crossings:0},dx,dz)
    if(!w||w.floor!==floor||w.paid!==paid||w.crossings!==0||
      Math.abs(w.p[1]-engine.data.levels[floor])>.001)return null
    return w.p
  }
  if(!Number.isFinite(engine.data.levels[floor]))return bad(end)
  return check(end,()=>move(point,0,0),move)
}

export function gangnamSupport(mover,end,stationFareZoneAt){
  const clean=r=>r?.grounded&&!r.blocked&&r.level===end.floor&&xyz(r.point)&&
    stationFareZoneAt(end.floor,r.point)===end.paid?r.point:null
  return check(end,()=>clean(mover.reset(end.point.slice(),end.floor)),
    (p,x,z)=>clean(mover.move(p,{x,z},end.floor)))
}
