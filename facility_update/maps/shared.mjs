import assert from 'node:assert/strict'
export const xyz=p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite)
export const horizontal=(a,b)=>Math.hypot(a[0]-b[0],a[2]-b[2])
export const middle=(a,b)=>a.map((v,i)=>(v+b[i])/2)
export const axis=(a,b)=>{
  const n=horizontal(a,b)
  return n>1e-7?[(b[0]-a[0])/n,(b[2]-a[2])/n]:null
}
export const endpoint=(point,floor,paid,dir)=>({point:[...point],floor:floor??null,paid:paid??null,axis:dir??null})
export function link(input,reasons=[]){
  const why=reasons.filter(Boolean)
  return {...input,eligible:!why.length,why:why.join('|')||'model-observation-only',
    operationVerified:false,fieldVerified:false,routeEligible:false}
}
export function station(id,key,links,extra={}){
  const used=new Set()
  for(const l of links){
    assert(['gate','elevator','stairs','escalator'].includes(l.kind))
    assert(l.id&&l.physicalId&&l.provenance&&l.why)
    assert.equal(l.eligible,l.why==='model-observation-only')
    for(const a of [l.from,l.to]){
      assert(xyz(a.point))
      assert(a.axis===null||a.axis.length===2&&Math.abs(Math.hypot(...a.axis)-1)<.0001)
      if(l.eligible)assert(a.paid!=null&&a.floor)
    }
    if(l.eligible){
      assert(l.directionKnown)
      if(l.kind==='gate'){
        assert(l.from.floor===l.to.floor)
        assert(l.from.paid!==l.to.paid)
      }else{
        assert(l.from.paid===l.to.paid)
        assert(l.from.floor!==l.to.floor)
      }
    }
    const k=l.id+'#'+l.direction
    assert(!used.has(k),'duplicate directed ID in '+id+': '+k)
    used.add(k)
    l.directionId=k
  }
  return {station:id,key,frame:'app-local-xyz-m',fieldVerified:false,operationVerified:false,
    links,...extra}
}
export function gatePair(base,a,b,oneWay,test){
  const center=base.center??middle(a.point,b.point)
  const pairs=oneWay?[[a,b]]:[[a,b],[b,a]]
  return pairs.map(([p,q],i)=>{
    const dir=axis(p.point,q.point)
    const from={...p,axis:dir},to={...q,axis:dir}
    const passed=!!dir&&test(from,to)
    return link({...base,kind:'gate',direction:i?'reverse':'forward',directionKnown:true,
      from,to,center,crossingProbe:passed},[!dir&&'missing-axis',from.floor!==to.floor&&'floor-conflict',
      (from.paid==null||to.paid==null||from.paid===to.paid)&&'fare-conflict',!passed&&'gate-probe-failed'])
  })
}
