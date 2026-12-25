// Register one independent local map zone. No test observations and no auto-flip.
function check(ok){if(!ok)throw new RangeError('Unusable survey alignment');}
const distinct=values=>new Set(values).size===values.length;
const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
const radial=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
// Bind the survey control points to the loader's current asset AND coordinate
// axes. No actual coordinates are exported to the research repository.
import {createHash} from 'node:crypto';
export function alignmentKey(app,station,digest){
  check(/^[a-f0-9]{64}$/.test(digest));
  const axes=[[0,0],[50,0],[0,50]].map(([x,z])=>{
    const {latitude,longitude}=app.stationToGeo(station.key,x,z);
    check(Number.isFinite(latitude)&&Number.isFinite(longitude));
    return [latitude.toFixed(9),longitude.toFixed(9)];
  });
  return createHash('sha256').update(JSON.stringify([station.id,station.key,digest,axes])).digest('hex');
}
export function fitFrame(app,station,digest,controls){
  check(controls.station===station.id&&controls.map===digest&&controls.registration===alignmentKey(app,station,digest));
  check(controls.source==='survey_control'&&typeof controls.level==='string'&&Number.isInteger(controls.floor));
  const samples=controls.samples;
  check(Array.isArray(samples)&&samples.length>=4&&distinct(samples.map(p=>p.id)));
  const pairs=samples.map(p=>{
    check(p.role==='fit'||p.role==='check');
    check(typeof p.id==='string'&&p.id&&[p.x,p.z,p.latitude,p.longitude].every(Number.isFinite));
    const q=app.geoToStation(station.key,p.latitude,p.longitude);
    return {p:[p.x,p.z],q:[q.x,q.z],role:p.role};
  });
  for(let i=0;i<pairs.length;i++){
    for(const j of pairs.slice(0,i))check(radial(pairs[i].p,j.p)>.1&&radial(pairs[i].q,j.q)>.1);
  }
  const train=pairs.filter(a=>a.role==='fit'),hold=pairs.filter(a=>a.role==='check');
  check(train.length>=3&&hold.length>=1);
  const center=k=>[0,1].map(j=>avg(train.map(u=>u[k][j])));
  const f=center('p'),t=center('q');
  let dot=0,cross=0,xx=0,zz=0,xz=0;
  for(const {p,q} of train){
    const x=p[0]-f[0],z=p[1]-f[1],u=q[0]-t[0],v=q[1]-t[1];
    dot+=x*u+z*v;cross+=x*v-z*u;xx+=x*x;zz+=z*z;xz+=x*z;
  }
  const scale=xx+zz;
  check(scale>0&&(xx*zz-xz*xz)/(scale*scale)>1e-4);
  const a=dot/scale,b=cross/scale,k=a*a+b*b;
  check(Number.isFinite(k)&&k>0);
  const project=(x,z)=>[t[0]+a*(x-f[0])-b*(z-f[1]),t[1]+b*(x-f[0])+a*(z-f[1])];
  const inverse=(x,z)=>[f[0]+(a*(x-t[0])+b*(z-t[1]))/k,f[1]+(-b*(x-t[0])+a*(z-t[1]))/k];
  const maximum=group=>Math.max(...group.map(({p,q})=>radial(project(...p),q)));
  const stats={scale:Math.sqrt(k),fit:train.length,checks:hold.length,
    maxFitM:maximum(train),maxCheckM:maximum(hold)};
  // This adapter assumes model distances already use metres. A schematic
  // requiring a large rescale needs a new physical map, even for a good fit.
  const eligible=stats.maxCheckM<=2&&stats.maxFitM<=2&&Math.abs(stats.scale-1)<=.02;
  const usable=eligible&&controls.reviewed===true;
  const level=controls.level,floor=controls.floor,id=station.id;
  return {stats,usable,
    locate(latitude,longitude){
      check(usable);
      const q=app.geoToStation(station.key,latitude,longitude);
      return inverse(q.x,q.z);
    },
    sample(output,availableMs){
      check(output.station===id&&Number.isSafeInteger(availableMs)&&availableMs>=output.ms);
      const lost={available_ms:availableMs,status:output.status==='missing'?'no_fix':'unconfirmed'};
      if(!usable||output.floor!==level||output.status!=='mapped'||!Number.isSafeInteger(output.sensorMs)
          ||output.sensorMs<0||output.sensorMs>output.ms||availableMs-output.sensorMs>501)return lost;
      const [x,,z]=output.point;
      const geo=app.stationToGeo(station.key,...project(x,z));
      return {...geo,floor,station:id,sensor_ms:output.sensorMs,available_ms:availableMs,status:'confirmed'};
    }};
}
