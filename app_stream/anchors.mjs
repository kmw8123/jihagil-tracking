// Only this isolated comparison build consumes the verified observation pair.
import {gangnamLinks} from '../mobile_links/links.mjs'
import {landingView} from '../link_evidence/view.mjs'
import evidence from 'virtual:jihagil-evidence'
const observations=new WeakMap()
export async function prepareDoors(map,catalog,zoneAt){
  try{
    const links=gangnamLinks(map,catalog,zoneAt)
    const copy=await landingView(links,evidence)
    observations.set(map,{key:JSON.stringify(links),copy})
  }catch{
    // A mismatch disables the optional evidence, not the GPS application.
    observations.delete(map)
  }
}
export function bindDoors(config,map){
  const data=observations.get(map)
  if(data&&data.key===JSON.stringify(config.links))config.links=structuredClone(data.copy)
  return config
}
