// Interface and geometry regressions only. These are not field observations.
import {MapDisplay,cellSurface,interchangeSurface,levelCode,gap} from './tracking.mjs';
import {gangnam} from './gangnam.mjs';
import assert from 'node:assert/strict';
import {json} from './source.mjs';
import {fileURLToPath} from 'node:url';
const weights=json(fileURLToPath(new URL('../temporal_vote/time.json',import.meta.url)));

function replay(model,unit,stats,angle){
  let [x,,z]=unit.point;
  const tracker=new MapDisplay(model,unit,0);
  const start=[...unit.point],level=levelCode(unit.floor);
  if(!Number.isFinite(level)){stats.unknownFloor++;return;}
  stats.started++;
  const shape=[[0,0],[.33,0],[.66,0],[.68,.4],[.68,.8],[.68,1.2],[.68,1.6],[.68,2.0],
    [.81,2.25],[1.22,2.58],[1.25,2.6],[1.6,2.6],[2.,2.6],[2.5,2.6],[3.,2.6],[3.3,2.6],
    [3.6,2.6],[3.6,2.6],[3.6,2.6],[3.6,2.6],[3.6,2.6],[3.6,2.6],[2,2],[1,1],[0,0]];
  for(const pair of shape)for(let k=0;k<angle;k++)[pair[0],pair[1]]=[-pair[1],pair[0]];
  let moved=false;
  for(const [tick,[a,b]] of shape.entries()){
    const ms=tick*500,prior=shape[Math.max(0,tick-1)],before=[...unit.point];
    const grid=tick%2?null:{tick,candidates:[[x+a+.6,z+b,.73],[x+a-4,z+b,.18]]};
    const row=tracker.step({station:unit.id,ms,sensorMs:tick===20?null:ms,
      base:[x+a,z+b,tick===18?level+99:level],delta:[a-prior[0],b-prior[1]],reference:level,grid});
    if(tick===20||tick===18){
      assert.equal(row.status,tick===20?'missing':'level_pending');
      assert.deepEqual(unit.point,before);
    }else if(tick%2===0&&Number.isFinite(row.proposal))stats.evaluated++;
    if(gap(unit.point,start)>.1)moved=true;
    stats[row.status]=(stats[row.status]??0)+1;
    stats.ticks++;
  }
  stats.moving+=Number(moved);
  return moved;
}
export async function exercise(app,station,world){
  const stats={started:0,moving:0,ticks:0,unknownFloor:0,notGrounded:0,evaluated:0};
  stats.origins=0;
  stats.reachable=0;
  function verify(create){
    stats.origins++;
    let moved=false;
    for(let angle=0;angle<4;angle++){
      const unit=create();
      if(!unit){stats.notGrounded++;break;}
      if(replay(weights,unit,stats,angle))moved=true;
    }
    stats.reachable+=Number(moved);
  }
  if(world.map){
    for(const i of new Set(world.agents))verify(()=>cellSurface(app,world.map,i));
  }else if(world.engine){
    for(const node of world.doc.nodes.filter(n=>n.kind==='exit'))
      verify(()=>interchangeSurface(station.id,world.engine,node));
  }else{
    const g=await gangnam(app,world.gates);
    try{
      for(const node of world.doc.nodes.filter(n=>n.kind==='exit')){
        verify(()=>g.begin(node.position,node.level));
      }
    }finally{g.dispose();}
  }
  return stats;
}
