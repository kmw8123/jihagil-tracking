// Local source audit only. Do not bundle station archives or coordinates.
import {readFileSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {createHash} from 'node:crypto'
import {gangnamMetadata} from '../mobile_links/links.mjs'
import {gangnamConfig} from '../landing_session/config.mjs'

const sha=b=>createHash('sha256').update(b).digest('hex')
const requireEvidence=(ok,code)=>{if(!ok)throw Error('Evidence rejected: '+code)}
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b)
const one=(rows,test)=>{
  const items=rows.filter(test)
  requireEvidence(items.length===1,'missing or ambiguous record')
  return items[0]
}
const source='research/2026-12-02/'
const extra={
  'src/data/registeredElevators.ts':'5f5100b27b90005e6f96d2ea9c7dfe40d37f2e19887254d08bce2270df472a04',
  'src/services/gpsSurfaces.ts':'c3a4e7e7312f52787900846297b5b540aa4f65ca6bf0b82919f2651076df482b',
  'public/models/gangnam-smap-original.glb':'4d7bc0433dfe42789217ada1f89933df6ae9c81164b95ab925dd1047b48f9789',
  [source+'integration/decoded-geometry.bin']:'f5defca727498f0e386095b886de35efae94a7736136ecc4b65149c045f0e842',
  [source+'integration/decoded-geometry.json']:'a1b01614448912bff00db5616c75a46cd07827dd36fe5ca9821e9cdc02d3e57d',
  [source+'coverage/elevator-shaft-audit.json']:'07c2b4ef29c087864f3da387d214cf06236c0ee2c7e436bd0a6d9fd627e00c21',
  [source+'coverage/connector-collision-validation.json']:'385ec6d71a054fbb58c1617d2129fbb5fd1911972ac60cba9e25873a12efd9be',
  [source+'coverage-sources/manifest.json']:'a8cc4a84ec15265099adfc508839a826cd21d1626285bbd6c35c9eac6b1e8d2a',
  [source+'coverage-sources/seoulmetro-facilities-current.json']:'a02c4ecafdf06e1f8086ccbbc11817070a940229630aab70f757f51b8e79480d',
  [source+'coverage-sources/sisul-gangnam-facilities.html']:'28f2c8226014475260c6de2571b50e2bbc679810817db99fe436fbc111c38dac'
}
function pinned(root){
  const report=readFileSync(new URL('../mobile_links/report.json',import.meta.url))
  const base=JSON.parse(report).source
  const core=Object.fromEntries(Object.entries(base.app)
    .filter(([k])=>!/(ddp|wangsimni|interchange)/.test(k)))
  const checks={...core,'links.mjs':base.analysis['links.mjs'],'support.mjs':base.analysis['support.mjs']}
  requireEvidence(sha(JSON.stringify(checks))==='88d3eb5286c4aca66a633281977b76ce2d94fc86e3677ae7e585b9301d3dae47','mobile source list')
  const files={...core,...extra}
  const bytes=k=>readFileSync(join(root,k))
  function check(){
    for(const [k,v] of Object.entries(files))requireEvidence(sha(bytes(k))===v,k)
    for(const k of ['links.mjs','support.mjs'])
      requireEvidence(sha(readFileSync(new URL('../mobile_links/'+k,import.meta.url)))===base.analysis[k],k)
  }
  check()
  return {check,files,bytes,json:k=>JSON.parse(bytes(k))}
}

// Re-check membership on the decoded source triangles, including their floor
// group. A nearby obstacle, a generic floor height or a cabin centre cannot
// substitute for the ramp and hall triangles.
const sub=(a,b)=>a.map((v,i)=>v-b[i])
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0)
function geometry({files,bytes,json}){
  const key=source+'integration/decoded-geometry.'
  const meta=json(key+'json'),buf=bytes(key+'bin')
  requireEvidence(meta.geometrySha256===sha(buf)&&meta.source.sha256===files['public/models/gangnam-smap-original.glb'],'model chain')
  function triple(d,i){
    requireEvidence(i>=0&&i<d.count&&d.components===3,'triangle reference')
    const offset=d.byteOffset+12*i
    return [0,4,8].map(k=>d.type==='Uint32Array'?buf.readUInt32LE(offset+k):buf.readFloatLE(offset+k))
  }
  return (floor,id,index,point,ground=false)=>{
    const p=meta.primitives[id]
    requireEvidence(p.id===id&&p.nodeName===(floor==='G'?'1F':floor),'primitive floor')
    const [a,b,c]=triple(p.indices,index).map(i=>triple(p.positions,i))
    const u=sub(b,a),v=sub(c,a),w=sub(point,a)
    const uu=dot(u,u),vv=dot(v,v),uv=dot(u,v),wu=dot(w,u),wv=dot(w,v)
    const det=uu*vv-uv*uv
    const x=(wu*vv-wv*uv)/det,y=(wv*uu-wu*uv)/det
    const error=Math.hypot(...w.map((t,i)=>t-x*u[i]-y*v[i]))
    requireEvidence(det>0&&error<.001&&Math.min(x,y,1-x-y)>=-.0001,'source triangle mismatch')
    if(ground)requireEvidence((u[2]*v[0]-u[0]*v[2])/Math.sqrt(det)>.99,'walkable face')
  }
}

export function metroRow(data,exit){
  requireEvidence(exit===1||exit===10,'exit without operator floor pair')
  const row=one(data,r=>r.stn_cd==='0222'&&r.stn_nm==='강남(2)'&&r.elvtr_se==='EV'&&
    r.instl_pstn===exit+'번 출입구')
  requireEvidence(row.opr_sec==='B1-1F'&&row.elvtr_nm==='승강기)엘리베이터-강남 '+exit+'번 출구측 외부#'+
    (exit===1?'1':'2'),'operator stop pair')
  // The historical use_yn value is NOT a live operation measurement.
  return row
}
function verifySources(inputs,raw,config){
  const {files,json,bytes}=inputs
  const at=geometry(inputs),dir=source+'coverage-sources/'
  const manifest=json(dir+'manifest.json')
  const item=name=>{
    const row=one(manifest,r=>r.file===name)
    requireEvidence(row.sha256===files[dir+name],'archive hash')
    return row
  }
  const metro=item('seoulmetro-facilities-current.json')
  requireEvidence(metro.form.infId==='OA-15994'&&new URL(metro.url).hostname==='datafile.seoul.go.kr','operator dataset')
  const mall=item('sisul-gangnam-facilities.html')
  const html=bytes(dir+mall.file).toString('utf8')
  requireEvidence(mall.url==='https://sisul.or.kr/gha/store/fclt.do?key=2309210003&sc_mallSn=19'&&
    /<strong class="ti">엘리베이터<\/strong>[\s\S]{0,700}1번, 8번, 10번 출구 방면/.test(html),'mall record')
  const data=json(dir+metro.file).DATA
  const shaft=json(source+'coverage/elevator-shaft-audit.json')
  requireEvidence(shaft.modelSha256===files['public/models/gangnam-smap-original.glb']&&
    raw.input_hashes['src/data/registeredElevators.ts']===files['src/data/registeredElevators.ts'],'model registration')
  const stairs=one(json(source+'coverage/connector-collision-validation.json').rows,r=>r.id==='stairs-exit9')
  requireEvidence(stairs.bodyIntersectionCount===6,'review exit 9 from scratch')
  const approved=[]
  for(const [exit,ramp,hall] of [[1,335,228],[10,5,198],[8,421,279]]){
    const id='ev-exit'+exit,key=id+':G-B1'
    const pair=one(shaft.rows,r=>r.id===key&&r.facilityId===id)
    requireEvidence(pair.verticalSegmentHorizontalDrift===0&&!pair.crossesB4TrackStrip&&pair.landings.length===2,'shaft')
    const forward=one(raw.connectors,r=>r.id===key+':forward')
    const reverse=one(raw.connectors,r=>r.id===key+':reverse')
    requireEvidence(same(forward.path_xyz,reverse.path_xyz.slice().reverse()),'asymmetric pair')
    for(const level of ['G','B1']){
      const nodeId=id+'-'+level.toLowerCase()
      const node=one(raw.nodes,n=>n.id===nodeId)
      const endpoint=one(pair.landings,l=>l.id===nodeId)
      requireEvidence(node.kind==='elevator'&&node.paid===false&&node.level===level&&
        node.evidence==='documented'&&node.sourceIds.includes('smap-original')&&
        node.sourceIds.includes(exit===8?'surface-elevators-v5':'metro-elevators-v5')&&
        endpoint.level===level&&same(endpoint.landing,node.position),'documented landing')
      const g=level==='G'
      at(level,g?5:60,g?ramp:hall,node.position,true)
      // The historical ray file predates a ramp waypoint change. Match each
      // current door and the ray triangle itself, not the old path hash.
      const door=one(endpoint.entryIntersections,k=>k.primitive===(g?36:134))
      at(level,door.primitive,door.triangle,door.point)
      // The G approach is on a ramp. Check the 3D ray length from the
      // source 1 m eye point instead of assuming a horizontal sightline.
      const eye=node.position.slice()
      eye[1]+=1
      requireEvidence(door.distance>0&&door.distance<2&&
        Math.abs(Math.hypot(...sub(door.point,eye))-door.distance)<.001,'door ray')
      for(const direction of ['east','west','north','south']){
        const ray=one(endpoint.sideRays,r=>r.direction===direction).nearest
        requireEvidence(ray&&ray.distance>0&&ray.distance<4,'shaft wall')
        at(level,ray.primitive,ray.triangle,ray.point)
      }
    }
    for(const r of [forward,reverse]){
      const a=r===forward?'G':'B1',b=r===forward?'B1':'G'
      requireEvidence(r.movement==='elevator'&&r.registration==='model-verified'&&
        r.facility_id===id&&r.physical_connector_id===key&&r.registered_bidirectional===true&&
        r.from_floor===a&&r.to_floor===b&&r.from_node===id+'-'+a.toLowerCase()&&
        r.to_node===id+'-'+b.toLowerCase()&&r.intermediate_stops.length===0&&
        r.operation_status==='unknown'&&r.evidence==='inferred','unverified source direction')
      const link=one(config.links,l=>l.id===r.id)
      requireEvidence(link.kind==='elevator'&&link.directionKnown&&!link.simulationOnly&&
        link.provenance==='inferred'&&link.geometryPeers===0&&link.originChoices===1&&
        link.targetFloors===1&&same(link.points,r.path_xyz),'ambiguous map registration')
      for(const side of ['from','to']){
        const end=link[side],node=one(raw.nodes,k=>k.id===r[side+'_node'])
        requireEvidence(end.floor===node.level&&end.paid==='outside'&&same(end.point,node.position),'fare or endpoint')
        const s=config.support(end)
        requireEvidence(s.grounded&&s.roundTrip&&s.offsetM<.01&&s.heightM<.05,'endpoint walk')
      }
      if(exit===8)continue // mall presence is not a documented stop pair
      metroRow(data,exit)
      approved.push(r.id)
    }
  }
  return {scope:'gangnam-landing-observation-v1',dataset:'OA-15994',retrievedAt:metro.retrievedAt,
    inventorySha256:sha(JSON.stringify(config.links)),inputsSha256:sha(JSON.stringify(files)),
    approved,operationVerified:false,fieldVerified:false,routeEligible:false}
}

// Build a real, isolated gangnamConfig so the production walking and fare
// boundaries are used by both the support probe and the approach checks.
export async function withGangnam(root,visit){
  root=resolve(root)
  const inputs=pinned(root),{json,bytes,files}=inputs
  const {createServer}=await import(pathToFileURL(join(root,'node_modules/vite/dist/node/index.js')))
  const server=await createServer({root,configFile:false,logLevel:'error',
    server:{middlewareMode:true,watch:null,hmr:false,ws:false},optimizeDeps:{noDiscovery:true,include:[]}})
  const get=name=>server.ssrLoadModule('/src/'+name+'.ts')
  let nav
  try{
    const {parsePositionLabMap}=await get('domain/positionLab')
    const {mergeStationInteractionMap,stationWalkingPassages}=await get('domain/stationInteractionMap')
    const {parseIsometricCatalog}=await get('domain/isometricCatalog')
    const {mergeStationDisplaySurfaces}=await get('domain/stationDisplaySurfaces')
    const {stationFareZoneAt}=await get('domain/stationFareZones')
    const {createModelNavigator}=await get('services/modelNavigation')
    const {withStationFloorClearance}=await get('services/positionLabMovementClearance')
    const {withStationSidewalks}=await get('services/stationSidewalkMovement')
    const {gangnamSurface}=await get('services/gpsSurfaces')
    const raw=json('public/position-lab-map.json')
    const name='public/models/gangnam-isometric-catalog.json'
    const initial=parseIsometricCatalog(json(name))
    const registry=json('public/models/gangnam-facility-access.json')
    const map=gangnamMetadata(mergeStationInteractionMap(parsePositionLabMap(raw),initial,registry,files[name]),raw)
    const catalog=mergeStationDisplaySurfaces(initial,json('public/models/gangnam-display-surfaces.json'),files[name])
    const blocks=Object.entries(catalog.floors).flatMap(([floor,d])=>d.objects.filter(x=>
      ['gate','fareFence'].includes(x.type)).map(x=>({...x,floor})))
    const passages=stationWalkingPassages(catalog.gatePassages)
    nav=await createModelNavigator(new Uint8Array(bytes('public/models/gangnam-navmesh.bin')))
    const independent=()=>withStationFloorClearance(withStationSidewalks(nav.createSurfaceMovement(passages,blocks)),catalog,map.connectors)
    const node=one(raw.nodes,r=>r.id==='ev-exit1-g')
    const config=gangnamConfig({point:node.position,floor:node.level,paid:'outside'},independent,map,catalog,gangnamSurface,stationFareZoneAt)
    const evidence=verifySources(inputs,raw,config)
    const result=await visit({config,evidence})
    inputs.check()
    return result
  }finally{
    nav?.dispose()
    await server.close()
  }
}
export const verifyGangnam=root=>withGangnam(root,({evidence})=>evidence)
if(process.argv[1]&&pathToFileURL(resolve(process.argv[1])).href===import.meta.url)
  console.log(JSON.stringify(await verifyGangnam(process.argv[2]),null,2))
