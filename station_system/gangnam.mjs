import {pathToFileURL} from 'node:url';
import {readFileSync} from 'node:fs';
import {gap,levelCode} from './tracking.mjs';
export async function gangnam(app,gates){
  const {init,importNavMesh,NavMeshQuery}=await import(pathToFileURL(app.path('node_modules/recast-navigation/index.mjs')));
  await init();
  const {navMesh}=importNavMesh(new Uint8Array(readFileSync(app.path('public/models/gangnam-navmesh.bin'))));
  const query=new NavMeshQuery(navMesh);
  const {createPositionLabMovement,moveKeyboardOnSurface}=await app.load('services/positionLabMovement');
  const {initialFareZone,walkFareStep}=await app.load('domain/stationFareZones');
  function begin(position,floor){
    const mover=createPositionLabMovement(query);
    const first=mover.reset([...position],floor);
    if(!first.grounded)return null;
    let p=first.point,zone=initialFareZone(floor,p);
    return {id:'st-0222',floor,get point(){return p;},get paid(){return zone;},
      accepts(level){return levelCode(floor)===level;},
      reaches(point){
        const probe=begin(p,floor);
        if(!probe||probe.paid!==zone)return false;
        const dx=point[0]-p[0],dz=point[2]-p[2],n=Math.max(1,Math.ceil(Math.hypot(dx,dz)/.12));
        if(n>11)return false;
        for(let j=0;j<n;j++){
          probe.move(dx/n,dz/n);
          if(probe.paid!==zone)return false;
        }
        return gap(probe.point,point)<.2;
      },
      move(dx,dz){
        const next=moveKeyboardOnSurface(mover,p,{x:dx,z:dz},floor);
        const step=next.grounded&&gap(p,next.point)<=1.50001&&walkFareStep(zone,floor,p,next.point,gates);
        if(!step){mover.reset(p,floor);return false;}
        const d=gap(p,next.point);
        p=next.point;zone=step.zone;
        return d>.001;
      }};
  }
  return {begin,dispose(){query.destroy();navMesh.destroy();}};
}
