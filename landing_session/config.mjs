import {gangnamLinks,interchangeLinks} from '../mobile_links/links.mjs'
import {interchangeSupport,gangnamSupport} from '../mobile_links/support.mjs'

// No reference to the navigation session or its mutable mover.
function configuration(key,origin,links,open,probe){
  const cache=new WeakMap()
  return {key,floor:origin.floor,links,open:(where=origin)=>open(where,false),
    probe:at=>open(at,true),
    support(end){
      if(!cache.has(end))cache.set(end,probe(end))
      return cache.get(end)
    }}
}
export function gangnamConfig(origin,independent,map,catalog,surface,zoneAt){
  let disposable
  return configuration('gangnam',origin,gangnamLinks(map,catalog,zoneAt),
    ({point,floor,paid},testing)=>{
      const mover=testing?(disposable??=independent()):independent()
      const start=mover.reset([...point],floor)
      if(!start.grounded||start.blocked||start.level!==floor)throw Error('Unsupported origin')
      const q=surface(mover,map,catalog,paid)
      return {point:start.point,walk:q.surface.walk,paid:()=>q.state.zone}
    },end=>gangnamSupport(disposable??=independent(),end,zoneAt))
}
export function interchangeConfig(key,initial,engine,surface){
  const origin={point:initial.p.slice(),paid:initial.paid,floor:initial.floor}
  return configuration(key,origin,interchangeLinks(engine),({point,floor,paid})=>{
    const q=surface(engine,{p:point.slice(),floor,paid,crossings:0})
    return {point:point.slice(),walk:q.surface.walk,paid:()=>q.state.paid}
  },end=>interchangeSupport(engine,end))
}
