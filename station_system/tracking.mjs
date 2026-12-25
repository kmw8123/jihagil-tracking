// Causal output adapter. The network works in local x,z metres, never WGS84 degrees.
import {TemporalGrid} from '../temporal_input/stream.mjs';

function require(ok){if(!ok)throw new RangeError('Invalid map frame or clock');}
export const gap=(a,b)=>Math.hypot(b[0]-a[0],b[2]-a[2]);
export class MapDisplay {
  constructor(weights,surface,startedMs,liftSession=null){
    this.liftSession=liftSession;
    require(Number.isSafeInteger(startedMs)&&startedMs>=0&&surface.id&&surface.floor);
    this.weights=weights;
    this.modelOrigin=0;
    this.model=new TemporalGrid(weights);
    this.surface=surface;
    this.started=startedMs;
    this.index=0;
    this.lastSensor=-1;
  }
  // Input level is the estimator's signed level. The caller maps labels explicitly.
  // Coordinates, candidates, and displacement must all be in the same local plane.
  step({station,ms,sensorMs,base,delta,reference,grid,sensors}){
    const tick=this.index;
    let s=this.surface;
    require(station===s.id&&ms===this.started+500*tick&&Number.isSafeInteger(ms));
    const missing=sensorMs===null;
    require(missing||(Number.isSafeInteger(sensorMs)&&sensorMs>=this.lastSensor&&sensorMs<=ms&&sensorMs>=0));
    const good=!missing&&ms-sensorMs<=501&&sensorMs>=this.started;
    const frame=good?{tick,base,delta,reference,grid}:
      {tick,base:[NaN,NaN,NaN],delta:[NaN,NaN],reference:NaN,grid:tick%2?null:{tick,candidates:[]}};
    const project=()=>{
      if(!this.modelOrigin)return this.model.step(frame);
      const j=tick-this.modelOrigin;
      if(tick%2===0)require(frame.grid?.tick===tick);
      return this.model.step({...frame,tick:j,grid:frame.grid?{...frame.grid,tick:j}:frame.grid});
    };
    let r=project();
    this.index++;
    if(!missing)this.lastSensor=sensorMs;
    const state={station,ms,sensorMs,fieldVerified:false};
    const valid=good&&r.position?.every(Number.isFinite);
    if(this.liftSession){
      // The rendered trajectory is speed-limited and can still be in the old
      // shaft after the estimator has reached an opposite-side landing.
      const eligible=valid&&reference===base[2]&&base.every(Number.isFinite);
      const result=this.liftSession.advance(s,ms,eligible?sensorMs:null,eligible?base:null,sensors);
      if(result){
        require(result.id===station&&result.paid===s.paid&&result.accepts(r.position[2]));
        // Discard the old horizontal trajectory only after the sensor and
        // graph confirmation. Preserve the half-second grid phase.
        this.modelOrigin=tick-tick%2;
        this.model=new TemporalGrid(this.weights);
        if(tick%2)this.model.step({tick:0,base:[NaN,NaN,NaN],delta:[NaN,NaN],reference:NaN,grid:{tick:0,candidates:[]}});
        r=project();
        this.surface=s=result;
        state.transition='elevator';
      }
    }
    if(!valid)return {...state,status:'missing'};
    const [x,z,level]=r.position,old=[...s.point];
    // Mesh labels can switch at the first stair tread. Continue following the
    // connected surface while the estimator still reports the departure level.
    // A conflicting observation itself never opens a path or changes a floor.
    if(!s.accepts(level)&&this.confirmed!==level)return {...state,status:'level_pending'};
    if(s.accepts(level))this.confirmed=level;
    const dx=x-old[0],dz=z-old[2],length=Math.hypot(dx,dz);
    // Never catch up across a receiver gap by spending the entire accumulated budget.
    const k=Math.min(1,1.5/Math.max(.001,length));
    const moved=s.move(dx*k,dz*k);
    require(gap(old,s.point)<=1.50001&&s.point.every(Number.isFinite));
    if(!s.accepts(level))return {...state,status:'level_pending'};
    const residual=Math.hypot(s.point[0]-x,s.point[2]-z);
    const status=residual>5?'unresolved':!moved&&length>.05?'blocked':'mapped';
    return {...state,status,point:[...s.point],floor:s.floor,paid:s.paid,active:r.active,
            residual,proposal:r.decision?.gain??null};
  }
}

export function cellSurface(app,map,start,paid=-1,transferred=false){
  const station=map.data.station;
  require(Number.isInteger(start)&&start>=0&&start<map.data.count&&!map.blockers.has(start));
  require(paid===-1||(Number.isInteger(paid)&&paid>=0&&paid<map.data.gates.length));
  let w={point:map.xyz(start),paid,transferred,i:start,arrived:false};
  return {id:station,get point(){return w.point;},get paid(){return w.paid>=0;},
    get bank(){return w.paid;},get transferred(){return !!w.transferred;},
    reaches(i){
      const point=map.xyz(i),dx=point[0]-w.point[0],dz=point[2]-w.point[2];
      const n=Math.max(1,Math.ceil(Math.hypot(dx,dz)/.10));
      if(n>13)return false;
      let probe=w;
      for(let j=0;j<n;j++){
        const next=map.walk(probe,dx/n,dz/n,Math.hypot(dx,dz)/n);
        if(next.paid!==w.paid||!!next.transferred!==!!w.transferred||Math.abs(probe.point[1]-next.point[1])>.06501)return false;
        probe=next;
      }
      return probe.i===i;
    },
    get floor(){return app.stationFloorLabel(station,map.floor(w.i),w.point[1],w.point[2]);},
    accepts(level){return levelCode(this.floor)===level;},
    move(dx,dz){
      const old=w.point;
      const next=map.walk(w,dx,dz,Math.hypot(dx,dz));
      if(gap(old,next.point)>1.50001)return false;
      w=next;
      return gap(w.point,old)>.001;
    }};
}
export function levelCode(label){
  if(label==='G')return 0;
  if(/^B[1-9][0-9]*$/.test(label))return -Number(label.slice(1));
  if(/^[1-9][0-9]*F$/.test(label))return Number(label.slice(0,-1));
  return NaN;
}
export function interchangeSurface(id,engine,node){
  let w=engine.pose(node);
  return {id,get point(){return w.p;},get floor(){return w.floor;},get paid(){return w.paid;},
    accepts(level){return level===levelCode(this.floor);},
    reaches(point){
      let probe=w;
      const dx=point[0]-w.p[0],dz=point[2]-w.p[2],n=Math.max(1,Math.ceil(Math.hypot(dx,dz)/.1));
      if(n>13)return false;
      for(let i=0;i<n;i++){
        probe=engine.walk(probe,dx/n,dz/n);
        if(!probe||probe.paid!==w.paid||probe.crossings!==w.crossings)return false;
      }
      return gap(probe.p,point)<.05;
    },
    move(dx,dz){
      const prev=w.p;
      const n=Math.max(1,Math.ceil(Math.hypot(dx,dz)/.15));
      for(let k=0;k<n;k++){
        const q=engine.walk(w,dx/n,dz/n);
        if(!q)break;
        w=q;
      }
      return gap(prev,w.p)>.001;
    }};
}
