import {passage} from '../joint_passage/model.mjs'
import {eligible} from '../hybrid_passage/model.mjs'
import {norm} from '../surface.mjs'

export function change(values,limit,old){
  if(values.length!==3||!values.every(Number.isFinite))return 0
  const [lo,mid,hi]=values.slice().sort((a,b)=>a-b)
  if(hi-lo>limit||Math.abs(mid-old)>1)return 0
  return Math.min(.1,Math.max(-.1,(mid-old)/2))
}

export function fast(input,limit){
  if(!(limit>0&&Number.isFinite(limit)))throw Error('Invalid pressure range')
  const tracker=passage(input),values=[]
  let n=0,moved=false,origin,offset=0,key=null
  const diag={changes:0,max:0}
  return {diag,get beam(){return tracker.beam},get attempts(){return tracker.attempts},
    step({ms,delta,pressure}){
      const good=Number.isFinite(pressure)&&pressure>=250&&pressure<=1150
      const out=tracker.step({ms,delta,pressure:good?pressure*Math.exp(offset/8434.5):pressure})
      if(good){
        origin??=pressure
        if(!moved&&norm(delta)<1e-8&&Math.abs(8434.5*Math.log(pressure/origin))<=.30)
          origin+=(pressure-origin)/++n
        else moved=true
      }
      const p=tracker.beam[0]
      if(!good||!norm(delta)||out.event||!eligible(input.graph,tracker.beam)){
        values.length=0;key=null
        return out
      }
      const id=JSON.stringify([p.floor,p.paid,p.key])
      if(id!==key){values.length=0;key=id}
      values.push(input.origin.point[1]-p.point[1]-8434.5*Math.log(pressure/origin))
      if(values.length>3)values.shift()
      const step=change(values,limit,offset)
      if(step){offset+=step;diag.changes++;diag.max=Math.max(diag.max,Math.abs(offset))}
      return out
    }
  }
}
