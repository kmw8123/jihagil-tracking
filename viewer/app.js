import {init,colors,valid,floorName} from './scene.js';
const $=id=>document.getElementById(id);
const icons={
  help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 5 2.3L12 13v1m0 3v.2',
  layers:'M12 3l10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5',
  split:'M3 4h18v16H3zM12 4v16',
  cube:'M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5m-9 5v10',
  frame:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
  target:'M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0M12 1v3m0 16v3M1 12h3m16 0h3',
  plus:'M5 12h14M12 5v14',minus:'M5 12h14',close:'M5 5l14 14M5 19L19 5',
  begin:'M5 5v14M19 5L8 12l11 7z',back:'M16 5l-8 7 8 7',next:'M8 5l8 7-8 7',
  play:'M6 4l14 8-14 8z',pause:'M6 4h3v16H6zM15 4h3v16h-3z',
  flag:'M5 21V4q4-3 8 0t7 0v10q-3 3-7 0t-8 0',
  gate:'M3 20h4V4H3zM17 20h4V4h-4zM10 11l2-2 2 2m-2-2v9',stairs:'M3 18h6v-6h6V6h6M3 10l7-7m-5 0h5v5',
  lift:'M3 21h18V7H3zM12 7v14M6 4l2-2 2 2m4-2 2 2 2-2'
};
function icon(k){return '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="'+icons[k]+'"/></svg>'}
for(const b of document.querySelectorAll('[data-icon]'))b.insertAdjacentHTML('afterbegin',icon(b.dataset.icon));
$('help').onclick=()=>$('about').showModal();
$('close').onclick=()=>$('about').close();

const show=Object.fromEntries(Object.keys(colors).map(k=>[k,k!=='raw']));
let data=null, map, split=false, tick=0, config, playing=false, playStart=0, requested=0, dirty=false;
const fmt=(n,d=1)=>Number.isFinite(n)?n.toFixed(d):'—';
const clock=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+String(Math.floor(t)%60).padStart(2,'0');
const floor=f=>f===null?'이동 중':f===0?'지상':f<0?'B'+(-f):f+'F';
const distance=(a,b)=>valid(a)&&valid(b)?Math.hypot(a[0]-b[0],a[1]-b[1]):null;
const type=['','개찰구','계단','승강기','에스컬레이터'];
async function get(url){
  const res=await fetch(url);if(!res.ok)throw new Error(url+' '+res.status);
  return res.json();
}
function repaint(){
  if(!dirty){dirty=true;requestAnimationFrame(()=>{dirty=false;if(data)draw()})}
}
function error(e){
  console.error(e);pause();$('notice').hidden=false;
  $('notice').textContent='보행을 표시할 수 없어요. WebGL과 역별 실험 파일을 확인해 주세요.';
}
async function load(changed){
  const id=++requested;
  pause();data=null;
  $('notice').hidden=false;$('notice').textContent='보행 궤적을 불러오는 중입니다';
  try{
    const site=$('station').value;
    if(changed||!map||map.site!==site){
      $('route').disabled=true;$('rep').disabled=true;
      const [m,routes]=await Promise.all([get('/api/map?site='+site),get('/api/routes?site='+site)]);
      if(id!==requested)return;
      map={...m,site,routes};
      $('route').replaceChildren(...routes.map(r=>new Option(
        String(r.route_index+1).padStart(2,'0')+' · '+(r.id.includes('stairs')?'계단':'승강기')+' · '+clock((r.n-1)/2),r.route_index)));
      $('rep').replaceChildren();
      $('route').disabled=false;$('rep').disabled=false;
    }
    const reps=map.routes[$('route').selectedIndex].available, current=+$('rep').value;
    $('rep').replaceChildren(...reps.map(i=>new Option((i+1)+'회차',i,false,i===current)));
    const d=await get('/api/scene?site='+site+'&route='+$('route').value+'&rep='+$('rep').value);
    if(id!==requested)return;
    d.radial=d.truth.map((v,i)=>distance(v,d.estimate[i]));
    d.baseRadial=d.truth.map((v,i)=>distance(v,d.base[i]));
    d.receipt=Array(d.t.length).fill(null);
    for(const [i,x,z] of d.fixes)d.receipt[i]=distance([x,z],d.truth[i]);
    data=d;view.load(map,data);
    $('seek').max=d.t.length-1;$('end').textContent='/ '+clock(d.t.at(-1));
    $('runID').textContent=d.id+' · '+$('rep').selectedOptions[0].text;
    const gate=d.events.find(e=>e[1]===1);
    tick=gate?Math.max(0,gate[0]-6):0;
    $('events').replaceChildren(...d.events.map(([index,kind,f,to])=>{
      const btn=document.createElement('button');btn.dataset.tick=index;
      btn.innerHTML=icon(['','gate','stairs','lift','stairs'][kind])+type[kind]+' '+floor(f)+(f===to?'':' → '+floor(to))+'<time>'+clock(d.t[index])+'</time>';
      btn.onclick=()=>seek(index);return btn;
    }));
    for(const [id,prefix] of [['rateA','base'],['rateB','']]){
      const hit=prefix?d.baseHit:d.hit,use=prefix?d.baseUse:d.use;
      const count=hit.filter((v,i)=>v&&use[i]).length,n=use.filter(Boolean).length;
      const ratio=n?100*count/n:0;
      $(id).textContent=count+' / '+n+'　'+fmt(ratio)+'%';
      $(id).nextElementSibling.firstElementChild.style.width=ratio+'%';
    }
    $('notice').hidden=true;draw();
  }catch(e){if(id===requested)error(e)}
}
function draw(){
  const d=data,i=tick;
  view.render(i,show,split);
  $('seek').value=i;$('time').textContent=clock(d.t[i])+'.'+(i%2?5:0);
  const actual=floor(d.floor[i]),est=d.valid[i]?floor(d.estimateFloor[i]):'미확정';
  const state=!d.use[i]?'출발':!d.known[i]?'층간 이동':!d.valid[i]?'미확정':d.hit[i]?'적중':!d.same[i]?'층 불일치':!d.corridor[i]?'통로 불일치':'3m 초과';
  $('status').textContent=state;$('status').dataset.type=d.use[i]?(d.hit[i]?'good':'bad'):'';
  for(const k of ['along','lateral']){
    const v=d[k][i];$(k).innerHTML=(v>0&&k==='along'?'+':'')+fmt(v,2)+' <span>m</span>';
    $(k).className=k==='along'&&Math.abs(v)>3?'warn':'';
  }
  $('radial').textContent=fmt(d.radial[i],2)+' m';
  $('levels').textContent=actual+' / '+est;
  $('corridor').textContent=!d.known[i]||!d.valid[i]?'확인 불가':d.corridor[i]?'일치':'불일치';
  const pair=(title,value,key)=>'<span data-key="'+key+'"><b>'+title+'</b><em>'+value+'</em></span>';
  $('badgeA').innerHTML=split?pair('기존',d.baseValid[i]?floor(d.baseFloor[i]):'미확정','base'):
    pair(floorName(d.floor[i]),d.paid[i]===null?'이동 중':d.paid[i]?'개찰 안쪽':'개찰 바깥','truth');
  $('badgeB').innerHTML=pair('비교',est,'estimate');
  const event=d.events.find(e=>Math.abs(e[0]-i)<=4);
  $('bubble').textContent=event?type[event[1]]+(event[1]===1?' 통과':' · '+floor(event[2])+' → '+floor(event[3])):d.floor[i]===null?'층간 이동 중':'';
  for(const btn of $('events').children)btn.setAttribute('aria-current',String(event?.[0]===+btn.dataset.tick));
  chart();
}
function chart(){
  const d=data,c=$('chart'),ctx=c.getContext('2d'),w=c.clientWidth,h=c.clientHeight;
  const scale=Math.min(2,devicePixelRatio);
  const width=Math.round(w*scale),height=Math.round(h*scale);
  if(c.width!==width||c.height!==height){c.width=width;c.height=height}
  ctx.setTransform(scale,0,0,scale,0,0);ctx.clearRect(0,0,w,h);
  const key=$('signal').value,a=key==='fixes'?d.receipt:d[key];
  const b=key==='along'?d.baseAlong:key==='radial'?d.baseRadial:null;
  const unit={along:'m',radial:'m',height:'m',pressure:'hPa',steps:'걸음',fixes:'m'}[key];
  const color={along:colors.estimate,radial:colors.estimate,height:'#047f81',steps:'#8453be',pressure:'#047f81',fixes:'#cb7810'}[key];
  $('value').textContent=fmt(a[tick],key==='pressure'?2:1)+' '+unit;
  const vals=a.concat(b||[]).filter(Number.isFinite);
  if(b||key==='steps')vals.push(0);
  if(key==='along')vals.push(-4,4);
  const lo=vals.length?Math.min(...vals):0,hi=Math.max(lo+.01,...vals);
  const x=i=>10+i/(d.t.length-1)*(w-20),y=v=>8+(hi-v)/(hi-lo)*(h-34);
  ctx.font='11px system-ui';ctx.lineWidth=1;
  for(let n=0;n<=4;n++){
    const i=Math.round(n*(d.t.length-1)/4);
    ctx.fillStyle='#e1e8eb';ctx.fillRect(x(i),3,1,h-23);
    ctx.textAlign=n===0?'left':n===4?'right':'center';
    ctx.fillStyle='#647b85';ctx.fillText(clock(d.t[i]),x(i),h-3);
  }
  if(key==='along'){ctx.fillStyle='#00a07a13';ctx.fillRect(10,y(3),w-20,y(-3)-y(3))}
  ctx.fillStyle='#cbd7da';ctx.fillRect(10,y(Math.min(hi,Math.max(lo,0))),w-20,1);
  function plot(series,tint){
    let active=false;ctx.beginPath();ctx.strokeStyle=tint;ctx.lineWidth=1.8;
    series.forEach((v,i)=>{
      if(v==null){active=false;return}
      if(key==='fixes'){ctx.fillStyle=tint;ctx.fillRect(x(i)-2,y(v)-2,4,4);return}
      if(active)ctx.lineTo(x(i),y(v));else ctx.moveTo(x(i),y(v));active=true;
    });
    ctx.stroke();
  }
  if(b)plot(b,colors.base);
  plot(a,color);
  ctx.fillStyle='#168f7a';
  for(const [i] of d.events)ctx.fillRect(x(i)-2,h-22,4,5);
  ctx.fillStyle='#203e4d';ctx.fillRect(x(tick)-.7,1,1.4,h-18);
  ctx.beginPath();ctx.arc(x(tick),a[tick]==null?h-22:y(a[tick]),4.4,0,Math.PI*2);ctx.fill();
}
function pause(){playing=false;$('play').innerHTML=icon('play');$('play').ariaLabel='재생'}
function seek(n){if(!data)return;pause();tick=Math.max(0,Math.min(data.t.length-1,n));repaint()}
let timer;
function play(){
  if(!data)return;
  if(playing){pause();return}
  if(tick===data.t.length-1)tick=0;
  playing=true;$('play').innerHTML=icon('pause');$('play').ariaLabel='일시정지';
  playStart=performance.now()-data.t[tick]*1000/(+$('speed').value);
  cancelAnimationFrame(timer);if(!tick)repaint();
  function step(now){
    if(!playing||!data)return;
    const n=Math.min(data.t.length-1,Math.floor(Math.max(0,now-playStart)*$('speed').value/500));
    if(n!==tick){tick=n;repaint()}
    if(tick===data.t.length-1)pause();else timer=requestAnimationFrame(step);
  }
  timer=requestAnimationFrame(step);
}
function compare(active){
  split=active;$('stage').classList.toggle('split',active);
  $('single').setAttribute('aria-pressed',String(!active));$('double').setAttribute('aria-pressed',String(active));repaint();
}
$('station').onchange=()=>load(true);
$('route').onchange=$('rep').onchange=()=>load(false);
$('play').onclick=play;
$('single').onclick=()=>compare(false);
$('double').onclick=()=>compare(true);
$('reset').onclick=()=>seek(0);
$('next').onclick=()=>seek(tick+1);
$('back').onclick=()=>seek(tick-1);
$('miss').onclick=()=>{
  if(!data)return;
  const start=(v,i)=>data.use[i]&&!v&&(!data.use[i-1]||data.hit[i-1]);
  const list=data.hit.map((v,i)=>start(v,i)?i:-1).filter(i=>i>=0);
  if(list.length)seek(list.find(i=>i>tick)??list[0]);else $('bubble').textContent='모든 시점 적중';
};
$('seek').oninput=e=>seek(+e.target.value);
$('signal').onchange=repaint;
$('speed').onchange=()=>{if(playing){pause();play()}};
for(const btn of $('legend').children)btn.onclick=()=>{
  const key=btn.dataset.key;
  show[key]=!show[key];btn.setAttribute('aria-pressed',String(show[key]));repaint();
};
document.onkeydown=e=>{
  if(!data||$('about').open||['SELECT','INPUT'].includes(e.target.tagName))return;
  const move={ArrowLeft:tick-1,ArrowRight:tick+1,Home:0,End:data.t.length-1};
  if(e.code==='Space'&&e.target.tagName!=='BUTTON'){e.preventDefault();play()}
  if(e.code in move){e.preventDefault();seek(move[e.code])}
};
let view;
try{
  view=init($('view'),repaint);
  $('plus').onclick=()=>view.zoom(.8);$('minus').onclick=()=>view.zoom(1.25);
  $('follow').onclick=()=>{view.reset();repaint()};
  $('orbit').onclick=view.orbit;$('frame').onclick=()=>data&&view.overview();
  new ResizeObserver(repaint).observe($('map'));
  config=await get('/api/config');
  for(const opt of [...$('station').options])if(!config.sites.includes(opt.value))opt.remove();
  $('station').value=config.site;$('kind').textContent=config.custom?'모의 보행 · 내 실험':'모의 보행';
  await load(true);
}catch(e){error(e)}
