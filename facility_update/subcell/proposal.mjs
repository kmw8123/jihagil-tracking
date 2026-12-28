import {moves} from '../floor_bank/bank.mjs'

export function continuous(delta,pitch,prior){
  const q=moves(delta,pitch,prior), [x,z]=delta, d=Math.hypot(x,z)
  if(!d)return q
  const angles=d*Math.sin(prior.angle_rad)<pitch?[0,-prior.angle_rad,prior.angle_rad]:[0]
  for(const a of angles){
    const c=Math.cos(a),s=Math.sin(a)
    const dx=c*x-s*z, dz=s*x+c*z
    if(!q.some(v=>Math.hypot(v.dx-dx,v.dz-dz)<1e-7))
      q.push({dx,dz,d,a,k:0})
  }
  return q
}
