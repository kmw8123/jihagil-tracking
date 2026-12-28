// Node-only audit using the app's pinned local geometry and the real movement API.
import {readFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {join,resolve} from 'node:path'
import {createHash} from 'node:crypto'
import {gangnamMetadata,gangnamInventory,interchangeInventory} from './links.mjs'
import {gangnamSupport,interchangeSupport} from './support.mjs'

const sha=bytes=>createHash('sha256').update(bytes).digest('hex')
export async function load(root,visitor,session){
  const path=key=>join(resolve(root),key)
  const bytes=key=>readFileSync(path(key))
  const json=key=>JSON.parse(bytes(key))
  const {createServer}=await import(pathToFileURL(path('node_modules/vite/dist/node/index.js')))
  const server=await createServer({root:resolve(root),configFile:false,logLevel:'error',
    server:{middlewareMode:true,watch:null,hmr:false},optimizeDeps:{noDiscovery:true,include:[]}})
  const get=name=>server.ssrLoadModule('/src/'+name+'.ts')
  let nav
  try {
    const {compileStation}=await get('domain/interchange')
    const surfaces=session?await get('services/gpsSurfaces'):null
    for(const name of ['ddp','wangsimni']){
      const data=json('src/data/'+name+'.json')
      const engine=compileStation(data)
      visitor(name,interchangeInventory(engine),end=>interchangeSupport(engine,end),data.levels,
        data.nodes.filter(n=>n.kind==='exit').map(n=>({floor:n.floor,paid:n.paid,point:engine.point(n)})),engine)
      if(session)await session(name,{engine,surfaces})
    }
    const {parsePositionLabMap}=await get('domain/positionLab')
    const {mergeStationInteractionMap,stationWalkingPassages}=await get('domain/stationInteractionMap')
    const {parseIsometricCatalog}=await get('domain/isometricCatalog')
    const {mergeStationDisplaySurfaces}=await get('domain/stationDisplaySurfaces')
    const {stationFareZoneAt}=await get('domain/stationFareZones')
    const {createModelNavigator}=await get('services/modelNavigation')
    const {withStationFloorClearance}=await get('services/positionLabMovementClearance')
    const {withStationSidewalks}=await get('services/stationSidewalkMovement')
    const raw=json('public/position-lab-map.json')
    const catalogBytes=bytes('public/models/gangnam-isometric-catalog.json')
    const sum=sha(catalogBytes)
    const initial=parseIsometricCatalog(JSON.parse(catalogBytes))
    const registry=json('public/models/gangnam-facility-access.json')
    const merged=mergeStationInteractionMap(parsePositionLabMap(raw),initial,registry,sum)
    const map=gangnamMetadata(merged,raw)
    const scene=mergeStationDisplaySurfaces(initial,json('public/models/gangnam-display-surfaces.json'),sum)
    const blocks=Object.entries(scene.floors).flatMap(([floor,d])=>d.objects.filter(x=>
      ['gate','fareFence'].includes(x.type)).map(x=>({...x,floor})))
    const passages=stationWalkingPassages(scene.gatePassages)
    nav=await createModelNavigator(new Uint8Array(bytes('public/models/gangnam-navmesh.bin')))
    const mover=withStationFloorClearance(withStationSidewalks(nav.createSurfaceMovement(passages,blocks)),scene,map.connectors)
    visitor('gangnam',gangnamInventory(map,scene,stationFareZoneAt),
      end=>gangnamSupport(mover,end,stationFareZoneAt),map.floor_heights,
      raw.nodes.filter(n=>n.kind==='exit').map(n=>({floor:n.level,point:n.position,
        paid:stationFareZoneAt(n.level,n.position)})),null,{raw,registry,map})
    if(session)await session('gangnam',{map,scene,stationFareZoneAt,surfaces,
      make:()=>withStationFloorClearance(withStationSidewalks(nav.createSurfaceMovement(passages,blocks)),scene,map.connectors)})
  }finally{
    nav?.dispose()
    await server.close()
  }
}
