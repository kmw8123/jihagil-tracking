import * as T from './vendor/three.min.js';

export const colors={truth:'#009474',base:'#356cde',estimate:'#ea503b',fixes:'#e98c16',raw:'#8453be'};
export const valid=p=>p&&Number.isFinite(p[0])&&Number.isFinite(p[1]);
export const floorName=f=>f==null?'층간 이동':f<0?'지하 '+(-f)+'층':f===0?'지상':f+'층';
const clamp=(x,a,b)=>Math.max(a,Math.min(x,b));
const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
const group=()=>new T.Group();
const boxGeo=new T.BoxGeometry();
const sphere=new T.SphereGeometry(1,16,12);
const ringGeo=new T.RingGeometry(.79,1,40);
const boxMat=new T.MeshLambertMaterial();
function mesh(parent,geo,color,x,y,z,sx,sy,sz,flat=false){
  const Mat=flat?T.MeshBasicMaterial:T.MeshLambertMaterial;
  const m=new T.Mesh(geo,new Mat({color}));
  m.position.set(x,y,z); m.scale.set(sx,sy,sz); parent.add(m);return m;
}
function remove(parent) {
  parent.traverse(o=>{
    if(o.isInstancedMesh)o.dispose();
    if(o.geometry&&![boxGeo,sphere,ringGeo].includes(o.geometry))o.geometry.dispose();
    if(o.material&&o.material!==boxMat){o.material.map?.dispose();o.material.dispose()}
  });
  parent.removeFromParent();
}
function blocks(parent){
  const blocks=[];
  return {add:(x,y,z,w,h,d,color,angle=0)=>blocks.push([x,y,z,w,h,d,color,angle]),
    emit(){
      const m=new T.InstancedMesh(boxGeo,boxMat,blocks.length);
      const item=new T.Object3D();
      blocks.forEach(([x,y,z,w,h,d,c,a],i)=>{
        item.rotation.y=-a;item.position.set(x,y,z);item.scale.set(w,h,d);
        item.updateMatrix();m.setMatrixAt(i,item.matrix);m.setColorAt(i,new T.Color(c));
      });
      parent.add(m);
    }};
}
function sign(parent,name,x,y,z) {
  const c=document.createElement('canvas');c.width=300;c.height=88;
  const g=c.getContext('2d');g.fillStyle='#203b49';g.beginPath();g.roundRect(2,2,296,84,23);g.fill();
  g.fillStyle='white';g.font='bold 42px "Malgun Gothic", sans-serif';g.textAlign='center';g.fillText(name,150,59);
  const tex=new T.CanvasTexture(c);tex.colorSpace=T.SRGBColorSpace;tex.minFilter=1006;tex.generateMipmaps=false;
  const obj=new T.Sprite(new T.SpriteMaterial({map:tex,transparent:true,depthTest:false}));
  obj.position.set(x,y,z);obj.scale.set(3,.88,1);obj.renderOrder=5;parent.add(obj);return obj;
}
function buildFloor(m,f){
  const world=group(), batch=blocks(world), b=batch.add;
  const markers=[],grid=new Map();
  // Use the exported 60 cm walk lattice. Off-grid samples are facility endpoints.
  for(const [x,z,level,paid] of m.points){
    if(level!==f)continue;
    const i=Math.round(x/.6),j=Math.round(z/.6);
    if(Math.abs(i*.6-x)+Math.abs(j*.6-z)>.035)continue;
    if(!grid.has(j))grid.set(j,new Map());
    grid.get(j).set(i,paid);
  }
  for(const [j,row] of grid){
    const indices=[...row.keys()].sort((a,b)=>a-b);
    for(let k=0;k<indices.length;){
      const i=indices[k],p=row.get(i);
      let n=1;
      while(indices[k+n]===i+n&&row.get(i+n)===p&&Math.floor((i+n)/4)===Math.floor(i/4))n++;
      const seam=j%4===0;
      b((i+(n-1)/2)*.6,-.22,j*.6+(seam?.009:0),.6*n-.015,.44,.6-(seam?.016:0),p?0xc7e1dd:0xf3e9d4);
      k+=n;
    }
  }
  const outline=m.outline?.[f===0?'G':f<0?'B'+(-f):f+'F']?.outline;
  for(const polygon of outline||[])for(const loop of polygon)for(let j=1;j<loop.length;j++){
    const [x,z]=loop[j-1],[xx,zz]=loop[j],len=dist(loop[j-1],loop[j]);
    if(len<.22)continue;
    const a=Math.atan2(zz-z,xx-x);
    b((x+xx)/2,.45,(z+zz)/2,len+.02,1.15,.14,0x91adb5,a);
    b((x+xx)/2,1.03,(z+zz)/2,len+.02,.08,.17,0xf3f9f8,a);
  }
  if(!outline){
    for(const [j,row] of grid)for(const i of row.keys()){
      for(const [di,dj] of [[1,0],[0,1],[-1,0],[0,-1]]){
        if(!grid.get(j+dj)?.has(i+di))
          b(i*.6+di*.29,.15,j*.6+dj*.29,di?.08:.605,.5,dj?.08:.605,0x80a8ae);
      }
    }
  }
  const gatePosts=[],lifts=[];
  function label(x,y,z,name){
    if(markers.some(s=>Math.hypot(s.position.x-x,s.position.z-z)<4))return;
    markers.push(sign(world,name,x,y,z));
  }
  for(const [index,[x,z,from,X,Z,to,kind,paid]] of m.links.entries()){
    if(from!==f)continue;
    const a=Math.atan2(Z-z,X-x),u=Math.cos(a),v=Math.sin(a);
    const local=(t,l,h,w,d,e,color)=>b(x+t*u-l*v,h,z+t*v+l*u,w,e,d,color,a);
    if(kind===1&&!paid){
      const c=Math.hypot(X-x,Z-z)/2,mid=[(X+x)/2,(Z+z)/2];
      for(const side of [-.65,.65]){
        const post=[mid[0]-v*side,mid[1]+u*side];
        if(gatePosts.some(p=>dist(p,post)<.1))continue;
        gatePosts.push(post);
        local(c,side,.51,1.74,.31,1.02,0x74939e);
        local(c,side,1.055,1.85,.32,.13,0x243e4a);
        local(c-.52,side,1.145,.34,.25,.055,0xb2dcf1);
        local(c-.924,side,.82,.04,.2,.13,0x22d59f);
        local(c,side*.68,.64,.09,.28,.5,0x77c7c2);
      }
      label(mid[0],2.55,mid[1],'개찰구');
    }else if(kind===3){
      if(lifts.some(p=>dist(p,[x,z])<1))continue;
      lifts.push([x,z]);
      local(1,0,1.35,1.94,2.45,2.7,0x335774);
      local(1,0,2.71,2.04,2.53,.17,0xd5edf4);
      for(const s of [-.43,.43])local(0,s,1.16,.13,.83,2.32,0xa2bbc5);
      local(-.04,.97,1.45,.12,.12,.28,0xf1c056);
      label(x+u,3.35,z+v,'승강기');
    }else if(kind===2||kind===4){
      // Only the first metre of relief is shown at a landing in the floor cutaway.
      const curve=m.vertical.filter(v=>v[3]===index), pts=curve.length>2?curve:[[x,z],[X,Z]];
      let length=0;
      for(let j=1;j<pts.length;j++){
        const [p,q]=pts[j-1],[r,s]=pts[j],d=Math.hypot(p-r,q-s);
        if(d<.01)continue;
        length+=d;
        const h=to>from?Math.min(1.5,length*.47):Math.max(.03,1.2-length*.47);
        const count=Math.ceil(d/.34);
        for(let k=0;k<count;k++) b(p+(r-p)*(k+.5)/count,h/2,q+(s-q)*(k+.5)/count,
          d/count-.008,h,1.72,j%2?0x9caeb8:0xdce6eb,Math.atan2(s-q,r-p));
      }
      label(x,2,z,(kind===2?'계단':'에스컬레이터')+(to>from?' ↑':' ↓'));
    }
  }
  batch.emit();
  return {world,markers};
}
function avatar(key) {
  const o=group(),color=colors[key];
  const m=mesh(o,sphere,color,0,1,0,.34,.45,.29);
  m.material.emissive.set(color).multiplyScalar(.14);
  mesh(o,sphere,0xffcf9f,0,1.53,.025,.347,.32,.333);
  mesh(o,sphere,0x324253,0,1.65,-.02,.374,.29,.36);
  for(const s of [-1,1]){
    mesh(o,sphere,0x354658,s*.159,.46,0,.132,.316,.141);
    mesh(o,sphere,0x263642,s*.159,.18,.061,.156,.108,.239);
    mesh(o,sphere,color,s*.319,1.048,0,.101,.21,.11);
    mesh(o,sphere,0xffcf9f,s*.341,.821,.041,.095,.14,.095);
    mesh(o,sphere,0x253743,s*.13,1.5,.327,.023,.04,.026);
  }
  mesh(o,sphere,color,0,1.799,0,.392,.231,.398);
  mesh(o,sphere,color,0,1.727,.294,.35,.056,.26);
  mesh(o,sphere,0x334962,0,1.012,-.259,.257,.309,.111);
  mesh(o,sphere,0xe8f3fa,0,.93,-.372,.134,.03,.023);
  const halo=mesh(o,ringGeo,0xffffff,0,.094,0,.755,.755,.755,true);halo.rotation.x=-Math.PI/2;
  const ring=mesh(o,ringGeo,color,0,.108,0,.68,.68,.68,true);ring.rotation.x=-Math.PI/2;
  return o;
}
function trail(key){
  const o=group(), a=key==='truth'?avatar(key):null;
  if(a)o.add(a);
  else {
    const s=key==='fixes'?.22:.34;
    mesh(o,sphere,0xffffff,0,.36,0,s+.08,s+.08,s+.08,true);
    const dot=mesh(o,sphere,colors[key],0,.36,0,s,s,s,true);
    dot.material.depthTest=false;dot.renderOrder=4;
    const ring=mesh(o,ringGeo,colors[key],0,.13,0,s+.23,s+.23,s+.23,true);
    ring.rotation.x=-Math.PI/2;
  }
  const geo=new T.BufferGeometry();
  const ribbon=new T.Mesh(geo,new T.MeshBasicMaterial({color:colors[key],side:T.DoubleSide,depthTest:false,transparent:true,opacity:.88,depthWrite:false}));
  ribbon.renderOrder=key==='truth'?2:1;
  function set(points,width) {
    geo.dispose();const coords=[];
    for(let i=1;i<points.length;i++){
      const p=points[i-1],q=points[i];
      const empty=()=>coords.push(...Array(18).fill(0));
      if(!valid(p)||!valid(q)||(key==='raw'&&i%2)){empty();continue}
      const [x,z]=p,[X,Z]=q,l=dist(p,q);
      if(l===0){empty();continue}
      const u=width*(Z-z)/l,v=width*(x-X)/l;
      coords.push(x-u,.1,z-v,x+u,.1,z+v,X-u,.1,Z-v,X-u,.1,Z-v,X+u,.1,Z+v,x+u,.1,z+v);
    }
    geo.setAttribute('position',new T.Float32BufferAttribute(coords,3));geo.computeBoundingSphere();
  }
  return {o,ribbon,set};
}
export function init(canvas, invalidate){
  const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:true,powerPreference:'high-performance'});
  renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));
  renderer.autoClear=false;renderer.setClearColor(0xd7e5e6,1);
  const camera=new T.OrthographicCamera(-1,1,1,-1,.1,3000);
  const scene=new T.Scene();
  scene.add(new T.HemisphereLight(0xffffff,0xb6cacc,1.99));
  const sun=new T.DirectionalLight(0xfff7e3,1.4);sun.position.set(-20,40,17);scene.add(sun);
  let map,walk,layer,floor,index=0,span=19,yaw=.52,pitch=.895,panX=0,panZ=0,fixed=null;
  const layers=new Map(), paths={};
  for(const key of Object.keys(colors)){
    const p=paths[key]=trail(key);scene.add(p.o,p.ribbon);
  }
  const lastFix=[];
  function load(m,data) {
    if(map!==m){for(const item of layers.values())remove(item.world);layers.clear();map=m;floor=undefined}
    walk=data;
    let fix=null,j=0;
    lastFix.length=0;
    walk.t.forEach((t,i)=>{
      while(j<walk.fixes.length&&walk.fixes[j][0]<=i)fix=walk.fixes[j++];
      lastFix.push(fix);
    });
    for(const [k,w] of Object.entries({base:.14,estimate:.105,truth:.087,raw:.081}))paths[k].set(walk[k],w);
    reset();
  }
  function reset(){
    span=19;fixed=null;panX=panZ=0;
    document.getElementById('follow').setAttribute('aria-pressed','true');
  }
  function zoom(n){span=clamp(span*n,7,650);invalidate()}
  function overview(){
    const x=walk.truth.map(p=>p[0]),z=walk.truth.map(p=>p[1]),range=a=>Math.max(...a)-Math.min(...a);
    const mid=a=>(Math.max(...a)+Math.min(...a))/2;
    const ratio=canvas.clientWidth/canvas.clientHeight/(document.getElementById('stage').classList.contains('split')?2:1);
    span=clamp(Math.hypot(range(x),range(z))*1.14/Math.min(1,ratio),16,650);
    pin([mid(x),mid(z)]);invalidate();
  }
  function pin(pt){fixed=pt;panX=panZ=0;document.getElementById('follow').setAttribute('aria-pressed','false')}
  function render(i,show,split){
    if(!walk)return;
    index=i;
    const f=walk.floor[i]??map.levels.reduce((a,b)=>Math.abs(a[1]-walk.height[i])<Math.abs(b[1]-walk.height[i])?a:b)[0];
    if(f!==floor){
      if(layer)layer.world.removeFromParent();
      if(!layers.has(f))layers.set(f,buildFloor(map,f));
      floor=f;layer=layers.get(f);scene.add(layer.world);
    }
    const width=canvas.clientWidth,h=canvas.clientHeight,w=width/(split?2:1);
    if(!w||!h)return;
    if(canvas.width!==Math.floor(width*renderer.getPixelRatio())||canvas.height!==Math.floor(h*renderer.getPixelRatio()))renderer.setSize(width,h,false);
    const pos=walk.truth[i];
    const center=fixed||pos;
    let full=span;
    if(!fixed)for(const k of ['base','estimate'])if(show[k]&&valid(walk[k][i]))full=Math.max(full,Math.min(span*2.4,dist(pos,walk[k][i])*2.55/Math.min(1,w/h)));
    const x=center[0]+panX,z=center[1]+panZ;
    const radius=full/2;
    Object.assign(camera,{left:-radius*w/h,right:radius*w/h,bottom:-radius,top:radius});
    camera.updateProjectionMatrix();
    camera.position.set(x+900*Math.cos(pitch)*Math.sin(yaw),900*Math.sin(pitch),z+900*Math.cos(pitch)*Math.cos(yaw));
    camera.lookAt(x,0,z);
    camera.updateMatrixWorld();
    // Keep facility labels legible, and away from the current positions.
    const overlaps=[];
    function pixel(p){
      const q=p.clone().project(camera);
      return [(1+q.x)*w/2,(1-q.y)*h/2];
    }
    for(const k of ['truth','base','estimate'])if(show[k]&&valid(walk[k][i])){
      const pair=walk[k][i];
      overlaps.push(pixel(new T.Vector3(pair[0],.8,pair[1])));
    }
    for(const m of layer.markers){
      m.visible=false;
      if(dist([x,z],[m.position.x,m.position.z])>full||full>41)continue;
      const ratio=full/h;
      m.scale.set(74*ratio,22*ratio,1);
      const [a,b]=pixel(m.position);
      for(let u=0;u<=3;u++){
        const y=b-24*u;
        if(a<39||a>w-39||y<14||y>h-14)break;
        if((a>w-98&&Math.abs(y-h/2)<118)||(a<210&&y<72)||(Math.abs(a-w*.5)<110&&y>h-68))continue;
        if(overlaps.some(([p,q])=>Math.abs(a-p)<67&&Math.abs(y-q)<31))continue;
        m.visible=true;m.center.y=.5-24*u/22;overlaps.push([a,y]);break;
      }
    }
    let start=i;
    while(start>0&&(walk.floor[start-1]===f||walk.floor[start-1]===null))start--;
    if(!fixed)start=Math.max(start,i-80);
    for(const [k,p] of Object.entries(paths)){
      const pt=k==='fixes'?lastFix[i]?.slice(1,3):walk[k][i];
      if(k!=='fixes')p.ribbon.geometry.setDrawRange(6*start,6*(i-start));
      if(!valid(pt))continue;
      p.o.position.set(pt[0],0,pt[1]);p.o.scale.setScalar(clamp(full/22,.74,3.2));
      if(k==='fixes')continue;
      const q=walk[k][Math.max(0,i-3)];
      if(valid(q))p.o.rotation.y=Math.atan2(pt[0]-q[0],pt[1]-q[1]);
    }
    renderer.setScissorTest(false);renderer.clear();
    renderer.setScissorTest(true);
    for(let side=0;side<(split?2:1);side++){
      for(const [k,p] of Object.entries(paths)){
        const active=show[k]&&(!split||k!==(side?'base':'estimate'));
        p.o.visible=Boolean(active&&(k==='fixes'?lastFix[i]:valid(walk[k][i])));
        p.ribbon.visible=k!=='fixes'&&active;
      }
      renderer.setScissor(side*w,0,w,h);renderer.setViewport(side*w,0,w,h);
      renderer.render(scene,camera);
    }
    const scale=full<11?1:full<21?2:full<65?5:full<170?10:50;
    document.querySelector('#scale span').textContent=scale+' m';
    document.querySelector('#scale i').style.width=(scale*h/full)+'px';
  }
  let down=null;
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.onpointerdown=e=>{down=e;canvas.setPointerCapture(e.pointerId)};
  canvas.onlostpointercapture=()=>down=null;
  canvas.onpointermove=e=>{
    if(!down||!walk)return;
    const dx=e.clientX-down.clientX,dy=e.clientY-down.clientY;
    if(down.button===2||e.shiftKey){
      if(!fixed)pin(walk.truth[index]);
      const d=span/canvas.clientHeight;
      panX-=d*(Math.cos(yaw)*dx+Math.sin(yaw)*dy/Math.sin(pitch));
      panZ-=d*(-Math.sin(yaw)*dx+Math.cos(yaw)*dy/Math.sin(pitch));
    }else{yaw-=dx*.008;pitch=clamp(pitch+dy*.007,.38,1.565)}
    down=e;invalidate();
  };
  canvas.onwheel=e=>{e.preventDefault();zoom(Math.exp(clamp(e.deltaY,-180,180)*.0018))};
  return {load,render,zoom,overview,reset,orbit(){pitch=pitch>1.45?.895:1.565;yaw=pitch>1.45?0:.52;invalidate()}};
}
