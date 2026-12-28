import {load} from '../mobile_links/load.mjs'
import {gangnamConfig,interchangeConfig} from '../landing_session/config.mjs'
import {mobile} from './maps/mobile.mjs'
import {surface} from './surface.mjs'
import {resolve} from 'node:path'
import {fileURLToPath} from 'node:url'

export async function stations(run){
  const root=resolve(fileURLToPath(new URL('../../station-guide/',import.meta.url)))
  const rows=await mobile(root)
  await load(root,()=>{},async (key,api)=>{
    const cfg=key==='gangnam'?gangnamConfig({floor:'G'},api.make,api.map,api.scene,api.surfaces.gangnamSurface,api.stationFareZoneAt)
      :interchangeConfig(key,{p:[0,0,0]},api.engine,api.surfaces.interchangeSurface)
    const map=rows.find(row=>row.key===key)
    await run(map,surface(cfg),cfg)
  })
}
