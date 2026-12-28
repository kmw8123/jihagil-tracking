// A full arc may include a few flat cells near its landing. Do not reuse
// the inside of a committed flight or gate as a flat feeder back to itself.
import {lane} from './model.mjs'
import {normalPlans} from './physical.mjs'
export function reserved(ctx,graph,nav,api){
  const cross=lane(nav)
  if(!cross||nav.needsTransfer)return {arrived:false,reason:'lane'}
  const avoidFlat=new Set(cross.slice(1,-1))
  for(const arcs of graph.from.values())for(const e of arcs){
    for(const i of e.path.slice(1,-1))avoidFlat.add(i)
  }
  const plan=normalPlans({...ctx,avoidFlat},[nav.begin.i],[nav.goal])
  return plan(nav,api,graph)
}
