// Read only the locally trusted PC app through its own loader. Do not copy assets.
import {readFileSync,existsSync} from 'node:fs';
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
export const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
export const json=p=>JSON.parse(readFileSync(p,'utf8').replace(/^\uFEFF/,''));
export async function source(folder){
  const root=resolve(folder);
  const path=(...parts)=>join(root,...parts);
  const read=(...parts)=>json(path(...parts));
  const data=p=>read('src/data',p+'.json');
  const {createServer}=await import(pathToFileURL(path('node_modules/vite/dist/node/index.js')));
  const server=await createServer({root,configFile:false,logLevel:'error',
    server:{middlewareMode:true,watch:null,hmr:false},optimizeDeps:{noDiscovery:true,include:[]}});
  const load=(p,q='')=>server.ssrLoadModule('/src/'+p+'.ts'+q);
  try{
    const {locations}=await load('domain/stationChoice');
    let mobile;
    try{
      globalThis.location={search:'?android=1'};
      mobile=(await load('domain/stationChoice','?mobile_trial=1')).locations;
    }finally{delete globalThis.location;}
    const {loadWalkRoutes}=await load('data/line1Walk');
    const {exitClosures}=await load('data/line1ExitNotice');
    const {stationToGeo,geoToStation}=await load('domain/stationGeo');
    const {StationSurface,stationFloorLabel}=await load('domain/physicalWalk');
    const {compileStation}=await load('domain/interchange');
    const models=data('line1SourceModels');
    const gapPath=path('artifacts/line1/connections/pending.json');
    const backlog=existsSync(gapPath)?json(gapPath):null;
    const app={root,path,read,data,locations,mobile,load,loadWalkRoutes,exitClosures,stationToGeo,
      geoToStation,StationSurface,stationFloorLabel,compileStation,models,backlog,close:()=>server.close()};
    assert.equal(new Set(locations.map(s=>s.id)).size,locations.length);
    assert(mobile.every(m=>locations.some(s=>s.id===m.id&&s.key===m.key)));
    return app;
  }catch(e){await server.close();throw e;}
}

export function layers(app,station){
  assert(app.locations.includes(station));
  const base=app.path('public/line1-physical',station.id);
  const bytes=readFileSync(join(base,'surface.bin'));
  const scene=readFileSync(join(base,'scene.bin'));
  const spec=readFileSync(join(base,'walk.json'));
  const doc=JSON.parse(spec);
  const n=scene.readUInt32LE(0);
  assert(n>0&&n%4===0&&n<scene.length);
  const header=JSON.parse(scene.subarray(4,4+n).toString('utf8'));
  assert.equal(doc.station,station.id);
  assert.equal(header.station,station.id);
  assert.equal(header.version,1);
  assert.equal(scene.length,4+n+header.parts.reduce((s,p)=>s+p.vertices*12+p.indices*4,0));
  assert.equal(bytes.byteLength,doc.count*8);
  assert(doc.pitch>0&&doc.levels.length);
  const buffer=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
  const map=new app.StationSurface(doc,buffer);
  const digest=hash([hash(spec),hash(scene),hash(bytes)].join('/'));
  return {doc,map,header,digest};
}
