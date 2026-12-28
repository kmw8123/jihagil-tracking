// Additional online UI state only. Never alter floor, fare, event queue,
// completed stage or the prior map filter.
export function riding(filter,sample){
  const top=filter.beam[0],height=filter.h.at(-1)
  const w=top?.lift
  if(!w||w.count<2||Math.hypot(...sample.delta)>1e-8||
     !Number.isFinite(sample.pressure)||!Number.isFinite(height))return null
  const e=w.e,l=e.link
  if(!l?.eligible||!l.directionKnown||l.observationOnly||l.simulationOnly||e.kind!=='elevator'||
      e.a.paid!==e.b.paid||top.paid!==e.a.paid||top.floor!==e.a.floor)return null
  const sign=Math.sign(e.b.point[1]-e.a.point[1])
  const h0=sign*(height-e.a.point[1]),remaining=sign*(e.b.point[1]-height)
  if(h0<.55||remaining<=.25)return null
  const previous=filter.h.at(-2)
  if(!Number.isFinite(previous)||sign*(height-previous)<.06)return null
  let total=0,agree=0
  for(const p of filter.beam){
    const weight=Math.exp(top.cost-p.cost)
    total+=weight
    if(p.lift?.e.link.directionId===l.directionId&&p.paid===top.paid&&p.floor===top.floor&&
        !p.cross&&!p.arrival)agree+=weight
  }
  if(!(total>0&&agree>=.8*total))return null
  return {ms:sample.ms,point:[top.point[0],height,top.point[2]],flight:{direction:l.directionId},
    paid:top.paid,kind:'elevator',ascending:sign>0,floor:null,event:null}
}
