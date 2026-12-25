// Structural replay only. Destination + lift direction here are synthetic
// assertions of the interface, never fed to field scoring or detector fitting.
import {source,json} from '../station_system/source.mjs';
import {primary,extended} from '../station_system/inventory.mjs';
import {MapDisplay,levelCode,gap} from '../station_system/tracking.mjs';
import {LiftSession} from './bridge.mjs';
import {catalog} from './catalog.mjs';
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
const model=json(fileURLToPath(new URL('../temporal_vote/time.json',import.meta.url)));
function emulate(unit,links,link,mode){
 const direction=Math.sign(link.to.point[1]-link.from.point[1]);
 const detector={update(ms){
    const observed=mode==='absent'?0:direction*(mode==='opposite'?-1:1);
    return {ms,direction:ms===500?observed:0,deltaHeight:observed*4};
 }};
 const tracker=new MapDisplay(model,unit,0,mode==='before'?null:new LiftSession(links,detector));
 const states=[];
 for(let tick=0;tick<4;tick++){
   const ms=tick*500, depart=tick<2, p=depart?link.from:link.to;
   const level=levelCode(p.floor);
   const row=tracker.step({station:link.id,ms,sensorMs:ms,base:[p.point[0],p.point[2],level],
      delta:[0,0],reference:level,grid:tick%2?null:{tick,candidates:[]}});
   states.push(row);
   if(tick<3)assert(!row.transition);
 }
 const row=states.at(-1);
 const reached=!!(row.transition==='elevator'&&row.floor===link.to.floor&&
    row.paid===link.paid&&row.status==='mapped'&&gap(row.point,link.to.point)<=.3);
 if(mode!=='positive')assert(!row.transition&&tracker.surface.floor===link.from.floor);
 if(reached){
   for(let tick=4;tick<=6;tick++){
     const p=link.to,level=levelCode(p.floor),ms=tick*500;
     const next=tracker.step({station:link.id,ms,sensorMs:ms,base:[p.point[0],p.point[2],level],
       delta:[0,0],reference:level,grid:tick%2?null:{tick,candidates:[]}});
     assert(next.status==='mapped'&&!next.transition&&gap(next.point,p.point)<=.3);
   }
 }
 return reached;
}
const app=await source(process.argv[2]);
const report={evidence:'synthetic_transfer_only',independent_walks:0,stations:{}};
try{
 for(const st of app.locations){
   const world=st.key.startsWith('l1-')?await extended(app,st):primary(app,st);
   const {links,issues,records,dispose}=await catalog(app,st,world);
   const stat={distinct:links.length,records,issues,unavailable:0,before:0,after:0,controls:0};
   try{
     for(const l of links){
       const unit=l.begin();
       if(!unit||unit.floor!==l.from.floor||unit.paid!==l.paid||!l.approachable(unit)){
         stat.unavailable++; continue;
       }
       stat.before+=Number(emulate(unit,links,l,'before'));
       for(const mode of ['absent','opposite']){
          emulate(l.begin(),links,l,mode);stat.controls++;
       }
       stat.after+=Number(emulate(l.begin(),links,l,'positive'));
     }
   }finally{dispose();}
   report.stations[st.id]=stat;
   if(stat.unavailable||stat.after!==stat.distinct||Object.keys(stat.issues).length)console.log(st.id,JSON.stringify(stat));
 }
}finally{await app.close();}
const totals={stations:Object.keys(report.stations).length,covered:0};
for(const s of Object.values(report.stations)){
 if(s.distinct)totals.covered++;
 for(const [k,v] of Object.entries(s))if(Number.isInteger(v))totals[k]=(totals[k]??0)+v;
}
report.totals=totals;
console.log(JSON.stringify(totals));
const path=new URL('./confirmed.json',import.meta.url);
if(process.argv.includes('--write'))writeFileSync(path,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
else assert.deepEqual(JSON.parse(readFileSync(path,'utf8')),report);
