// A separate viewer, never feeds back into the primary particles.
export function choose(graph,from,bank,dx,dz){
  if(dx===0&&dz===0)return from
  if(!bank.length)throw Error('Empty bank')
  let best=null
  for(const {state} of bank){
    const proposal=graph.display(from,state,dx,dz)
    if(!proposal)continue
    const [x,,z]=proposal.point
    let h3=0,h5=0,error=0
    for(const p of bank){
      const v=p.state.point,xx=v[0]-x,zz=v[2]-z
      const d2=xx*xx+zz*zz
      if(d2<=25)h5+=p.weight
      if(d2<=9)h3+=p.weight
      error+=Math.sqrt(d2)*p.weight
    }
    if(!best||h5>best.h5+1e-12||
       (Math.abs(h5-best.h5)<=1e-12&&(h3>best.h3+1e-12||
       (Math.abs(h3-best.h3)<=1e-12&&error<best.error-1e-12)))){
        best={proposal,h5,h3,error}
    }
  }
  return best?.proposal??null
}
