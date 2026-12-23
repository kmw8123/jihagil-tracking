// Local, trusted PC app only. Never persist the transient IPC geometry.
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {registerHooks} from 'node:module';
import {pathToFileURL} from 'node:url';
import {resolve, sep} from 'node:path';

const root = pathToFileURL(resolve('.')+sep);
const src = new URL('src/',root).href;
const files = {};
const hash = data => createHash('sha256').update(data).digest('hex');
function read(path) {
  const data = readFileSync(new URL(path,root));
  files[path] = hash(data);
  return data;
}
const hooks = registerHooks({
  resolve(specifier,context,next) {
    const local = context.parentURL?.startsWith(src) && specifier.startsWith('.') && !/\.\w+$/.test(specifier);
    return next(local ? specifier+'.ts' : specifier, context);
  },
  load(url, context, next) {
    if (!url.startsWith(src)) return next(url,context);
    const data = read('src/'+url.slice(src.length));
    if (url === src+'domain/stationFareZones.ts') {
      return {format:'module-typescript',shortCircuit:true,source:data.toString('utf8')+'\nexport {southEnd};\n'};
    }
    if (url === src+'services/stationWalkPlanner.ts') {
      // Expose the private station graph in this process only. Never call a journey planner.
      const source = data.toString('utf8');
      if (!source.includes('function createStationGraph(')) throw Error('Planner changed');
      return {format:'module-typescript',shortCircuit:true,source:source+'\nexport {createStationGraph, corridorKey};\n'};
    }
    return next(url,context);
  }
});
const {createModelNavigator} = await import(src+'services/modelNavigation.ts');
const {createStationGraph,corridorKey} = await import(src+'services/stationWalkPlanner.ts');
const {parsePositionLabMap} = await import(src+'domain/positionLab.ts');
const {parseIsometricCatalog} = await import(src+'domain/isometricCatalog.ts');
const {mergeStationInteractionMap,stationWalkingPassages} = await import(src+'domain/stationInteractionMap.ts');
const {mergeStationDisplaySurfaces} = await import(src+'domain/stationDisplaySurfaces.ts');
const {stationFareZoneAt:zone,walkFareStep:step,canEnterFareConnector:admit,fareGateSides,
       stationFareCuts,southEnd} = await import(src+'domain/stationFareZones.ts');
const {withStationFloorClearance} = await import(src+'services/positionLabMovementClearance.ts');
const {registeredGangnam} = await import(src+'data/registeredGangnam.ts');
hooks.deregister();

const check = ok => { if (!ok) throw Error('Unverified PC map or audit'); };
const asset = file => read('public/'+file);
const raw = asset('models/gangnam-isometric-catalog.json');
const catalog = parseIsometricCatalog(JSON.parse(raw));
const lanes = catalog.gatePassages;
const base = asset('position-lab-map.json'), registry = asset('models/gangnam-facility-access.json');
const map = mergeStationInteractionMap(parsePositionLabMap(JSON.parse(base)),catalog,JSON.parse(registry),hash(raw));
const scene = mergeStationDisplaySurfaces(catalog,JSON.parse(asset('models/gangnam-display-surfaces.json')),hash(raw));
const cabinets = Object.entries(scene.floors).flatMap(([floor,layer])=>layer.objects
  .filter(o=>o.type==='gate'||o.type==='fareFence').map(o=>({...o,floor})));
const {metadata,costs} = JSON.parse(asset('models/station-walk-costs.json'));
const mesh = asset('models/gangnam-navmesh.bin');
check(metadata.version===1 && metadata.map===hash(base) && metadata.catalog===hash(raw) &&
      metadata.registry===hash(registry) && metadata.navmesh===hash(mesh));
const audit = hash(JSON.stringify([lanes,cabinets,map.connectors,costs]));
const stats = {lanes:lanes.length, fences:cabinets.filter(c=>c.type==='fareFence').length};
const qa = name => JSON.parse(read('artifacts/station-screen-door-qa/'+name+'.json'));
for (const [name,key,count] of [['journey-replay','entries',96],['journey-transfers','transfers',16]]) {
  const report = qa(name);
  check(report.auditHash===audit && report.gateLanes===lanes.length && report.fences===stats.fences &&
        report.frames===report.auditedFrames && report.passed===count && report.cases.length===count);
  const used = new Set();
  for (const c of report.cases) {
    check(c.passed && c.arrived && c.fare.verified && c.fare.frames===c.frames &&
          c.fare.crossings.length && c.fare.crossings.length===c.fare.expected.length);
    for (const [i,hit] of c.fare.crossings.entries()) {
      const expected = c.fare.expected[i];
      check(hit.id===expected.id && hit.direction===expected.direction && lanes.some(l=>l.id===hit.id));
      used.add(hit.id);
    }
  }
  stats[key]={cases:count,frames:report.frames,distinct_lanes:used.size};
}
const perimeter = qa('fare-perimeter');
check(perimeter.lanes===lanes.length && !perimeter.bypasses && !perimeter.diagonalBypasses);
stats.perimeter_trials = perimeter.eligible+perimeter.diagonalAttempts;
const nav = await createModelNavigator(new Uint8Array(mesh),new Uint8Array(asset('models/gangnam-navmesh-stepfree.bin')));
const flat = (a,b)=>Math.hypot(a[0]-b[0],a[2]-b[2]);
const lerp = (a,b,t)=>a.map((v,k)=>v+t*(b[k]-v));
const key = (f,p)=>JSON.stringify([f,...p]);
const cuts = stationFareCuts.flatMap(c=>[
  [c.floor,c.axis==='x'?0:2,c.at],[c.floor,c.axis==='x'?2:0,c.lo],[c.floor,c.axis==='x'?2:0,c.hi]
]).concat([['B1',2,southEnd]]);

// Even a single chord can exit and return to the same zone. Split exactly at
// each registered axis boundary and query the original app classifier.
function plain(f,points) {
  const initial = zone(f,points[0]);
  for(let i=1;i<points.length;i++) {
    const a = points[i-1], b=points[i], knots=[0,1];
    if(zone(f,b)!==initial)return false;
    for(const [level,k,c] of cuts){
      if(f!==level||a[k]===b[k])continue;
      const t=(c-a[k])/(b[k]-a[k]);
      if(t>0&&t<1)knots.push(t);
    }
    knots.sort((a,b)=>a-b);
    for(let j=1;j<knots.length;j++){
      for(const t of [knots[j],(knots[j]+knots[j-1])/2])
        if(zone(f,lerp(a,b,t))!==initial)return false;
    }
  }
  return true;
}

const mover=withStationFloorClearance(nav.createSurfaceMovement(stationWalkingPassages(lanes),cabinets),scene,map.connectors);
function trace(f,points,gate=null) {
  let pose=mover.reset(points[0],f), state=zone(f,points[0]), hits=0;
  if(pose.blocked||!pose.grounded||flat(pose.point,points[0])>.04)return false;
  for(let i=1;i<points.length;i++){
    const a=points[i-1], b=points[i], n=Math.max(1,Math.ceil(flat(a,b)/.10));
    for(let j=1;j<=n;j++){
      const q=lerp(a,b,j/n), p=pose.point;
      pose=mover.move(p,{x:q[0]-p[0],z:q[2]-p[2]},f);
      if(!pose.grounded||flat(pose.point,q)>.04||Math.abs(pose.point[1]-q[1])>.4)return false;
      const next=step(state,f,p,pose.point,lanes);
      if(!next || (next.gateId && next.gateId!==gate))return false;
      if(next.gateId)hits++;
      state=next.zone;
    }
  }
  return hits===(gate?1:0) && state===zone(f,points.at(-1));
}

try {
  const graph = createStationGraph({navigator:nav,map,catalog},registeredGangnam.nodes);
  const gateEdges = [...graph.fixed].flatMap(([a,rows])=>rows.filter(e=>e.leg.kind==='gate')
    .map(e=>({a,b:e.to,leg:e.leg})));
  stats.directed_gates = gateEdges.length;
  const ref = JSON.parse(base);
  const originals = [...ref.connectors,...JSON.parse(registry).connectors,...JSON.parse(read('src/data/stationSlopeStairs.json')).connectors];
  check(originals.length===map.connectors.length && originals.every((o,i)=>o.id===map.connectors[i].id &&
        JSON.stringify(o.path_xyz)===JSON.stringify(map.connectors[i].path_xyz)));
  check(ref.walk_segments.length===map.walk_segments.length && ref.walk_segments.every((o,i)=>o.id===map.walk_segments[i].id));
  const allowedWalk = map.walk_segments.map(item=>plain(item.floor,item.path_xyz));
  const allowedFacility = map.connectors.map(c=>c.operation_status!=='unavailable'&&admit(zone(c.from_floor,c.path_xyz[0]),c));
  stats.excluded_walk=allowedWalk.filter(x=>!x).length;
  stats.excluded_connectors=allowedFacility.filter(x=>!x).length;
  const mouths = new Set(), gates=[], approaches=[];
  stats.controls={centre:0,bypass_rejected:0,reverse_zone_rejected:0};
  for(const lane of lanes){
    const f=lane.floor, sides=fareGateSides(lane);
    check(sides.a!==sides.b);
    for(const [a,b] of [[lane.a,lane.b],[lane.b,lane.a]]){
      const crossing=step(zone(f,a),f,a,b,lanes);
      check(crossing?.gateId===lane.id && crossing.zone===zone(f,b) && !plain(f,[a,b]));
      stats.controls.centre++;
      check(!step(zone(f,b),f,a,b,lanes)?.gateId);
      stats.controls.reverse_zone_rejected++;
      const k=a[0]===b[0]?0:2;
      for(const shift of [-1,1]){
        const offset=p=>p.map((v,i)=>i===k?v+shift*lane.width*.49:v);
        const p=offset(a),q=offset(b);
        check(zone(f,p)!==zone(f,q) && step(zone(f,p),f,p,q,lanes)===null);
        stats.controls.bypass_rejected++;
      }
    }
  }
  for(const {a,b,leg} of gateEdges){
    if(!trace(leg.floor,leg.points,leg.connectorId))continue;
    gates.push([leg.floor,...leg.points]);
    mouths.add(a); mouths.add(b);
  }
  stats.active_gates=gates.length;
  const targets=new Set();
  for(const n of JSON.parse(base).nodes)targets.add(key(n.level,n.position));
  for(const [i,c] of map.connectors.entries()){
    if(!allowedFacility[i])continue;
    targets.add(key(c.from_floor,c.path_xyz[0]));
    targets.add(key(c.to_floor,c.path_xyz.at(-1)));
  }
  let attempts=0;
  const {vertices:v,zones,walk}=graph;
  for(const u of mouths){
    const options=v.map((node,i)=>i).filter(j=>!mouths.has(j)&&zones[j]===zones[u]&&v[j].level===v[u].level&&
      targets.has(key(v[j].level,v[j].position)));
    for(const outbound of [true,false]){
      const choices=options.map(j=>outbound?[u,j]:[j,u]).map(([a,b])=>
        ({a,b,price:costs[corridorKey(v[a],v[b])]??(1000+flat(v[a].position,v[b].position))}))
        .sort((x,y)=>x.price-y.price);
      for(const {a,b} of choices){
        attempts++;
        const legs=walk(a,b);
        if(!legs?.length)continue;
        const points=[v[a].position,...legs.flatMap(l=>l.points),v[b].position]
          .filter((p,i,rows)=>!i||flat(p,rows[i-1])>1e-8);
        points[points.length-1]=v[b].position;
        if(points.length<2||!plain(v[a].level,points)||!trace(v[a].level,points))continue;
        approaches.push([v[a].level,points,outbound]);
        break;
      }
    }
  }
  stats.approaches=approaches.length;
  stats.attempts=attempts;
  stats.sources=Object.keys(files).length;
  if(process.argv[2]==='--pipe' && readFileSync(0,'utf8')==='passages-v1'){
    process.stdout.write(JSON.stringify({stats,files,allowedWalk,allowedFacility,gates,approaches}));
  } else console.log(JSON.stringify(stats));
} finally {
  nav.dispose();
}
