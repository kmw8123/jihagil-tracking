import {ShortGap} from '../short_gap/model.mjs'

export const direct=(x,z)=>({dx:x,dz:z,d:Math.hypot(x,z),rx:0,rz:0})
export function continuous(input,raw=false){
  if(input.map.frame!=='mobile-engine-local')throw Error('Continuous mobile surface required')
  const t=new ShortGap(input,true)
  t.t.displace=direct
  if(raw)t.course={update:v=>t.used=v.slice()}
  return t
}
