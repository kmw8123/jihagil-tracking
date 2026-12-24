import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {source,hash,layers} from './source.mjs';

function base(app,st){
  return {id:st.id,key:st.key,label:st.label,lines:st.lines,mobileMenu:app.mobile.some(m=>m.id===st.id),
    mobileTrial:false,fieldVerified:false,frame:'unverified',xyRoundTrip:null};
}
const count=(a,key)=>a.filter(x=>x.kind===key).length;
const distinct=a=>new Set(a).size;

export function roundTrip(app,st,xyz){
  const {stationToGeo,geoToStation}=app;
  let max=0, failed=0;
  for(const [x,,z] of xyz){
    try{
      const w=stationToGeo(st.key,x,z),q=geoToStation(st.key,w.latitude,w.longitude);
      const miss=Math.hypot(q.x-x,q.z-z);
      assert(Number.isFinite(miss));
      max=Math.max(max,miss);
    }catch{failed++;}
  }
  return {points:xyz.length,failed,maxMm:Math.ceil(1000*max)};
}
export async function extended(app,st){
  const {doc:d,map,header:h,digest}=layers(app,st);
  const routes=(await app.loadWalkRoutes(st.id)).filter(r=>r.boarding);
  const issues={},lifts=new Map(),points=[],choices=[];
  const issue=k=>{issues[k]=(issues[k]??0)+1;};
  const agents=[];
  for(const {id,boarding:r} of routes){
    assert(r.station===st.id);
    const q=d.routes[id];
    const numbered=/^\d+(?:-\d+)?$/.test(r.exit)&&(!r.startLabel||r.startLabel===r.exit+'번 출입구');
    const simulation=app.exitClosures.some(c=>c.station===st.id&&c.exit===r.exit);
    const tuple=[r.exit,r.line,r.platform,r.next,r.service,r.mode,numbered,simulation];
    choices.push(tuple);
    if(!q||q.reason||!q.start||!q.target){issue('definition');continue;}
    const start=map.nearest(q.start),end=map.nearest(q.target);
    if(start<0)issue('entry');
    if(end<0)issue('boarding');
    if(!q.gates?.length||q.gates.some(g=>!d.gates[g]))issue('fare');
    if(r.mode==='normal'&&(q.lift||q.entryLift||q.bridgeLift||q.paidLifts?.length||q.publicLifts?.length))issue('normalLift');
    if(start>=0)agents.push(start);
    points.push(q.start,q.target);
    for(const lift of [q.entryLift,q.lift,q.bridgeLift,...q.paidLifts??[],...q.publicLifts??[]].filter(Boolean)){
      const k=JSON.stringify([lift.upper,lift.lower]);
      if(!lifts.has(k)){
        const a=map.nearest(lift.upper),b=map.nearest(lift.lower);
        if(a<0||b<0)issue('lift');
        lifts.set(k,[a,b]);
      }
    }
  }
  if(d.sha!==h.sourceSha256)issue('sceneSource');
  if(!routes.length)issue('noMenu');
  const pending=app.backlog?.pending?.[st.id]?.items;
  const [regular,elevator]=['normal','elevator'].map(mode=>choices.filter(q=>q[5]===mode).length);
  const row={...base(app,st),digest,source:app.models[st.id]?'smap_available':'plan',
    artifact:app.backlog?.pending?.[st.id]?.area??null,
    levels:d.levels,walkable:d.count,unit:'cells',wall:h.parts.filter(q=>q.role==='wall').reduce((n,q)=>n+q.indices/3,0),
    wallUnit:'triangles',gates:d.gates.length,fareReturn:d.fareReturns?.length??0,
    exits:distinct(choices.filter(q=>q[6]).map(q=>q[0])),boarding:distinct(choices.map(q=>q.slice(1,5).join('|'))),
    normal:regular,elevator,express:choices.filter(q=>q[4]==='express').length,
    simulated:choices.filter(q=>q[7]).length,alternative:choices.filter(q=>!q[6]).length,
    stairs:d.stairs.length,escalators:d.escalators.length,lifts:lifts.size,
    pending:pending?.length??null,issues,xyRoundTrip:roundTrip(app,st,points),choices};
  return {row,map,agents,lifts};
}
export function primary(app,st){
  const g=st.key==='gangnam';
  const doc=g?app.read('public/position-lab-map.json'):app.data(st.key);
  const f=g?app.read('public/models/gangnam-display-surfaces.json').floors:app.data(st.key+'Floors');
  const levels=g?doc.floor_heights:doc.levels;
  const engine=g?null:app.compileStation(doc);
  const nodes=doc.nodes;
  const c=g?doc.connectors.map(r=>({kind:r.movement})):doc.edges;
  const gates=g?app.read('public/models/gangnam-isometric-catalog.json').gatePassages:engine.gates;
  const points=nodes.map(p=>g?p.position:engine.point(p));
  const sum=fn=>Object.values(f).reduce((n,v)=>n+fn(v),0);
  const row={...base(app,st),source:'base',artifact:st.key,digest:hash(JSON.stringify([doc,f,gates])),
    levels:Object.keys(levels),walkable:sum(v=>g?v.indices.length/3:v.original.length),
    unit:g?'triangles':'polygons',wall:g?sum(v=>v.wallIndices.length/3):null,wallUnit:g?'triangles':null,
    gates:gates.length,fareReturn:null,exits:count(nodes,'exit'),boarding:count(nodes,'platform'),
    normal:null,elevator:null,express:null,simulated:null,alternative:null,
    stairs:count(c,'stairs'),escalators:count(c,'escalator'),lifts:count(c,'elevator'),
    pending:null,issues:{},xyRoundTrip:roundTrip(app,st,points),
    choices:nodes.filter(n=>n.kind==='platform').map(n=>[null,n.line,n.id,n.next??n.label,null,null,null,null])};
  return {row,doc,engine,gates};
}
