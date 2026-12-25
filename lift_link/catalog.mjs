import {cellSurface,interchangeSurface,levelCode} from '../station_system/tracking.mjs';
import {gangnam} from '../station_system/gangnam.mjs';

// Use every published non-closure service, not the user's planned path. No
// invented reverse services. Preserve separate public and paid landing banks.
export async function catalog(app,st,world){
  const links=new Map(),issues={};
  let records=0,dispose=()=>{};
  function issue(key){issues[key]=(issues[key]??0)+1;}
  function add(from,to,paid,approachable,arrival,begin){
    records++;
    const a=levelCode(from.floor),b=levelCode(to.floor);
    if(!Number.isFinite(a+b)||!from.point.every(Number.isFinite)||!to.point.every(Number.isFinite))
      return issue('invalid');
    if(a===b)return issue('same_level');
    if((b-a)*(to.point[1]-from.point[1])<=0)return issue('height_sign');
    const key=JSON.stringify([from.point,to.point,from.floor,to.floor,paid]);
    if(!links.has(key))links.set(key,{id:st.id,from,to,paid,approachable,arrival,begin});
  }
  const {map,engine,doc}=world;
  if(map){
    const menu=await app.loadWalkRoutes(st.id);
    const landing=p=>{
      const i=map.nearest(p);
      if(i<0||map.blockers.has(i))return null;
      const point=map.xyz(i),floor=app.stationFloorLabel(st.id,map.floor(i),point[1],point[2]);
      if(Math.hypot(...point.map((v,j)=>v-p[j]))>.75)return null;
      return {point,floor,i};
    };
    for(const {id,boarding:q} of menu){
      if(!q||q.mode!=='elevator'||app.exitClosures.some(c=>c.station===st.id&&c.exit===q.exit))continue;
      const r=map.data.routes[id];
      if(!r||r.reason||!r.gates?.length)continue;
      const collect=(l,paid)=>{
        if(!l)return;
        const from=landing(l.upper),to=landing(l.lower);
        if(!from||!to||map.floor(from.i)!==l.fromFloor||map.floor(to.i)!==l.toFloor)
          return issue('no_landing');
        add(from,to,paid,s=>s.reaches(from.i),
          s=>cellSurface(app,map,to.i,s.bank,s.transferred),
          ()=>cellSurface(app,map,from.i,paid?r.gates[0]:-1));
      };
      for(const l of r.publicLifts??[])collect(l,false);
      collect(r.entryLift,false);
      collect(r.bridgeLift,!r.bridgeBeforeGate);
      for(const l of r.paidLifts??[])collect(l,true);
      collect(r.lift,!r.liftBeforeGate);
    }
  }else if(engine){
    const lookup=new Map(doc.nodes.map(q=>[q.id,q]));
    function register(a,b){
      if(a.paid!==b.paid)return issue('fare');
      const from={floor:a.floor,point:engine.point(a)},to={floor:b.floor,point:engine.point(b)};
      add(from,to,a.paid,s=>s.reaches(from.point),()=>interchangeSurface(st.id,engine,b),
        ()=>interchangeSurface(st.id,engine,a));
    }
    for(const e of doc.edges.filter(e=>e.kind==='elevator')){
      register(lookup.get(e.a),lookup.get(e.b));
      if(!e.oneWay)register(lookup.get(e.b),lookup.get(e.a));
    }
  }else{
    const g=await gangnam(app,world.gates);
    dispose=g.dispose;
    const {initialFareZone,canEnterFareConnector}=await app.load('domain/stationFareZones');
    for(const c of doc.connectors.filter(c=>c.movement==='elevator')){
      const from={floor:c.from_floor,point:c.path_xyz[0]},to={floor:c.to_floor,point:c.path_xyz.at(-1)};
      const zone=initialFareZone(from.floor,from.point);
      if(!canEnterFareConnector(zone,c)){issue('fare');continue;}
      add(from,to,zone,s=>s.reaches(from.point),()=>g.begin(to.point,to.floor),()=>g.begin(from.point,from.floor));
    }
  }
  return {links:[...links.values()],issues,records,dispose};
}
