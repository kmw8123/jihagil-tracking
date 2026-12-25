// Read-only diagnostic. Uses the app's graph, directed escalators and gate barriers.
// node stepfree_audit/probe.mjs ../station-guide [station id ...] > result.ndjson
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
const app=resolve(process.argv[2]??'../station-guide');
process.chdir(app);
const mod=p=>import(pathToFileURL(resolve(app,p)).href);
const {surface,simulate,digest}=await mod('scripts/expand-validate.mjs');
const {numberedOrigin}=await mod('scripts/numbered-origin.mjs');
const {StationNavigator}=await mod('src/domain/physicalWalk.ts');
const json=p=>JSON.parse(readFileSync(p,'utf8'));
const {pending}=json('artifacts/line1/connections/pending.json');
const db={...json('artifacts/line1/survey/engine.json'),...json('artifacts/line1/expansion/engine.json')};
const unique=a=>[...new Set(a)];
const uniqBy=(a,f)=>[...new Map(a.map(t=>[JSON.stringify(f(t)),t])).values()];
const dist=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
const services=t=>t.trains.split(' / ').map(q=>({'일반':'local','급행':'express','특급':'limited'}[q.split(' ')[0]]));
const check=(s,route)=>{
 const n=new StationNavigator(s,route);
 assert(n.bank>=0&&n.stepFree,'gate or mode');
 const path=n.routeFrom(n.begin,30000);
 assert(path.at(-1)===n.goal&&dist(s.xyz(n.begin.i),route.start)<.75&&dist(s.xyz(n.goal),route.target)<.75,'endpoint');
 assert(n.destination[n.begin.i]<0&&s.field(n.after,false,-Infinity,Infinity,false,true)[n.before]<0,'bypass');
 const a=simulate(n,path,null),b=simulate(n,path,{});
 assert(a.paid===1&&b.paid===1&&b.off&&a.rides===b.rides&&Math.max(a.maxRise,b.maxRise)<.06501,'motion');
 return {bank:n.bank,rides:a.rides};
};
for(const [id,m] of Object.entries(pending)){
 if(!m.items.length||process.argv.length>3&&!process.argv.slice(3).includes(id))continue;
 const dir='public/line1-physical/'+id,s=surface(dir);
 assert.equal(digest(dir),db[id].source,id+' stale engine');
 const book=db[id].rows.filter(t=>t.ok).map(t=>({...t,r:s.data.routes[t.id]}));
 assert(book.every(t=>t.r&&t.r.start&&t.r.target));
 // Verify published routes from numbered origins in the new corridor
 // map with the same no-bypass test used for experimental candidates.
 const confirmations={};
 if (id==='st-0412') {
  const added=book.filter(t=>t.mode==='elevator' && t.exit==='1');
  assert.equal(added.length,6);
  for(const t of added){
   const audit=check(s,t.r);
   assert.equal(audit.bank,t.bank);
   assert.equal(audit.rides,t.rides);
   confirmations[t.id]=audit;
  }
 }
 const elev=book.filter(q=>q.mode==='elevator');
 const lifts=uniqBy(elev.flatMap(({r})=>[r.entryLift,r.bridgeLift,r.lift,...r.publicLifts??[],...r.paidLifts??[]]).filter(Boolean),l=>[l.upper,l.lower]);
 const pos=p=>s.nearest(p);
 const edges=lifts.map(l=>[pos(l.upper),pos(l.lower)]);
 const gate=s.data.gates.map(b=>[-.9,.9].map(d=>s.nearest([b.lane[0]+d*b.normal[0],b.lane[1],b.lane[2]+d*b.normal[1]],.34)));
 const nodes=unique([...edges.flat(),...gate.flat(),...book.flatMap(t=>[pos(t.r.start),pos(t.r.target)])]).filter(k=>k>=0);
 // Optimistic reachability: no height window and both lift directions. Do not
 // publish a route on that basis. Use the live navigator for candidate validation.
 const reach=new Map(nodes.map(i=>[i,new Set()]));
 for(const dest of nodes){
   const field=s.field(dest,false,-Infinity,Infinity,true);
   for(const src of nodes)if(field[src]>=0)reach.get(src).add(dest);
 }
 function explore(keys,reverse){
  const seen=new Map(keys.map(k=>[k,[]]));
  for(const [i,path] of seen){
   if(!reach.has(i))continue;
   for(const j of (reverse?nodes.filter(k=>reach.get(k).has(i)):reach.get(i)))if(!seen.has(j))seen.set(j,path);
   for(const [ix,pair] of edges.entries())if(pair.includes(i)){
     const j=pair[1-pair.indexOf(i)];
     if(j>=0&&!seen.has(j))seen.set(j,path.concat(ix));
   }
  }
  return seen;
 }
 const suffixes=new Map(),rows=[];
 for(const [ix,t] of m.items.entries()){
  assert.equal(t.mode,'승강기 우선');
  const starts=uniqBy(book.filter(q=>q.exit===t.exit&&numberedOrigin(q.meta)),q=>q.r.start);
  // The audit uses the actual next stop on express trains in some cohorts.
  // Changdong labels the same Line 4 faces by direction, not track id.
  const face=q=>q.platform===t.platform||t.platform==='미확인'||
   (id==='st-0412'&&q.line==='line4'&&q.platform===t.next&&({'1':'노원','2':'쌍문'})[t.platform]===t.next);
  const ends=book.filter(q=>q.meta.lineName===t.line&&(q.next===t.next||q.actualNext===t.next)&&face(q));
  const after=ends.filter(q=>q.mode==='elevator');
  const src=explore(starts.map(q=>pos(q.r.start)),false),dst=explore(ends.map(q=>pos(q.r.target)),true);
  const before=gate.flatMap(([a],i)=>src.has(a)?[i]:[]);
  const behind=gate.flatMap(([,b],i)=>dst.has(b)?[i]:[]);
  const common=before.filter(b=>behind.includes(b));
  const reason=t.status!=='미연결'?'service':!starts.length?'noStart':!ends.length?'noTarget':!before.length&&!behind.length?'both':!before.length?'entry':!behind.length?'platform':!common.length?'separate':'potential';
  const alt=after.filter(q=>services(t).includes(q.service));
  const resumable=unique(alt.map(q=>q.exit)).sort();
  const hit=[],rejected=new Set();
  // Test the exact original public approach and landing of every compatible suffix.
  for(const a of starts)for(const b of uniqBy(alt,q=>[q.service,q.r.start,q.r.target,q.bank,q.r.entryLift,q.r.publicLifts,q.r.bridgeLift,q.r.lift,q.r.paidLifts])){
   if(!reach.get(pos(a.r.start))?.has(pos(b.r.start)))continue;
   const k=[a.id,b.id].join('/');
   if(!suffixes.has(k)){
     try{suffixes.set(k,check(s,{...b.r,start:a.r.start,level:a.r.level,number:t.exit}));}
     catch(e){suffixes.set(k,{error:e.message.slice(0,90)});}
   }
   const out=suffixes.get(k);
   if(out.error)rejected.add(out.error);
   else hit.push({origin:a.id,backup:b.id,...out});
  }
  rows.push({ix,reason,before,behind,common,resumable,menuServices:unique(ends.map(b=>b.service)),hit,rejected:[...rejected]});
 }
 console.log(JSON.stringify({id,name:m.name,lifts:lifts.length,rows,source:db[id].source,confirmations}));
}
