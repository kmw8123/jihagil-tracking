import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {LiftSession} from './bridge.mjs';
import {LiftDetector} from './detector.mjs';
import {MapDisplay,levelCode} from '../station_system/tracking.mjs';
const weights=JSON.parse(readFileSync(new URL('../temporal_vote/time.json',import.meta.url)));
const from={point:[0,0,0],floor:'B1'}, to={point:[15,4,3],floor:'1F'};
const station='sandbox';
const surface=which=>({...which,id:station,paid:false,move(){return false;},
  accepts(level){return levelCode(this.floor)===level;}});
const door={from,to,id:station,paid:false,approachable:()=>true,arrival:()=>surface(to)};
const pose=p=>[p.point[0],p.point[2],levelCode(p.floor)];
function testRig(links=[door],here=surface(from)){
 const session=new LiftSession(links,{update(ms,direction){return {ms,direction,deltaHeight:direction*4};}});
 let ms=-500;
 return (direction,loc=from,age=0)=>{ms+=500;return session.advance(here,ms,ms-age,loc&&pose(loc),direction);};
}
test('must observe a reachable door, matching level, and two fresh fixes',()=>{
 const step=testRig();
 assert.equal(step(0),null);
 assert.equal(step(1),null);
 assert.equal(step(0,to),null);
 assert.equal(step(0,to,500),null);
 assert.equal(step(0,to).floor,'1F');
});
test('no jumping to a different station, blocked door, duplicate, wrong fare or level',()=>{
 for(const choices of [[],[door,door],[{...door,id:'outside'}],[{...door,paid:true}],
    [{...door,approachable:()=>false}],[{...door,to:{...to,floor:'B2'}}],
    [{...door,arrival:()=>({...surface(to),paid:true})}],[{...door,arrival:()=>null}]]){
   const step=testRig(choices);
   for(const args of [[0],[1],[0,to],[0,to]])assert.equal(step(...args),null);
 }
});
test('refuse stale observations, reversal, missing fixes, distant positions and expired motion',()=>{
 for(const seq of [[[1]],[[0],[-1]],[[0],[1],[-1]],[[0],[1],[0,null]],
    [[0],[1],[0,to,502]],[[0],[1],[0,to,-2]],[[0],[1],...Array(9).fill([0])],
    [[0],[0,{...from,point:[22,0,0]}],[1]],[[0],[1,from,500]]]){
  const step=testRig();
  for(const args of [...seq,[0,to],[0,to]])assert.equal(step(...args),null);
 }
});
test('active long ride can finish after the first four seconds',()=>{
 const step=testRig();
 step(0);
 for(let i=0;i<26;i++)assert.equal(step(1),null);
 assert.equal(step(0,to),null);
 assert.equal(step(0,to).floor,'1F');
});
const mock=label=>({predict:()=>({label})});
function packet(i,dir=1){
 const rows=Array.from({length:i===0?1:10},(_,j)=>(10*i-(i?9-j:0))/20);
 return {acc:rows.map(t=>[t,0,0,9.8]),gyro:rows.map(t=>[t,0,0,0]),
  pressure:rows.map(t=>[t,1013*Math.exp(-dir*2*t/8434.5)])};
}
test('causal sensor ordering, missing barometer, stair predictions and pressure disagreement',()=>{
 const d=new LiftDetector(mock('ElevatorUp'));
 assert.throws(()=>d.update(0,{acc:[[.01,0,0,9.8]]}));
 d.update(0,packet(0));
 assert.throws(()=>d.update(500,packet(0)));
 assert.throws(()=>d.update(1000,packet(2)));
 for(const mode of ['no pressure','no acceleration','opposite','stairs','stationary','up','down']){
   const det=new LiftDetector(mock(mode==='stairs'?'Upstairs':mode==='down'?'ElevatorDown':'ElevatorUp'));
   const events=[];
   for(let i=0;i<12;i++){
     const p=packet(i,mode==='stationary'?0:mode==='opposite'||mode==='down'?-1:1);
     if(mode==='no pressure')delete p.pressure;
     if(mode==='no acceleration')delete p.acc;
     const r=det.update(500*i,p);
     if(r.direction)events.push(r.direction);
   }
   assert.deepEqual([...new Set(events)],mode==='up'?[1]:mode==='down'?[-1]:[]);
 }
});
test('no confirmation from one sensor window or stale data',()=>{
 const det=new LiftDetector(mock('ElevatorUp'));
 for(let i=0;i<4;i++)assert.equal(det.update(i*500,packet(i)).direction,0);
 assert.equal(det.update(2000,packet(4)).direction,1);
 for(let i=5;i<=7;i++)det.update(i*500);
 assert.equal(det.update(4000).direction,0);
});
test('end-to-end sensor packets to connected surfaces on both clock phases',()=>{
 for(const cross of [9,10]){
   const session=LiftSession.fromModel([door],mock('ElevatorUp'));
   const tracker=new MapDisplay(weights,surface(from),0,session);
   for(let i=0;i<cross+8;i++){
     const p=i>=cross-1?to:from,ms=i*500;
     const r=tracker.step({station,ms,sensorMs:ms,base:pose(p),delta:[0,0],
       reference:levelCode(p.floor),grid:i%2?null:{tick:i,candidates:[]},sensors:packet(i)});
     assert.equal(!!r.transition,i===cross);
     if(i>=cross){assert.equal(r.status,'mapped');assert.deepEqual(r.point,to.point);}
   }
 }
});
