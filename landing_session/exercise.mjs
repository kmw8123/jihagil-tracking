// Test entry only. Construct observations from geometry OUTSIDE the estimator.
// These are idealized motion/height signals, not volunteer measurements.
import {Landing} from './landing.mjs'

const flat=(a,b)=>Math.hypot(a[0]-b[0],a[2]-b[2])
function path(link){
  const p=link.points,from=p[0],to=p.at(-1)
  const dy=to[1]-from[1]
  const lengths=[0]
  for(let i=1;i<p.length;i++)lengths.push(lengths.at(-1)+flat(p[i-1],p[i]))
  const length=lengths.at(-1)
  const ticks=Math.max(10,Math.ceil(length/.55),Math.ceil(Math.abs(dy)/.4))
  function at(f){
    if(f===0||length===0)return from
    if(f===1)return to
    const d=f*length,i=lengths.findIndex(x=>x>=d)
    const u=(d-lengths[i-1])/(lengths[i]-lengths[i-1])
    return p[i].map((v,j)=>p[i-1][j]+u*(v-p[i-1][j]))
  }
  return {ticks,dy,at}
}
function trial(config,link,mode,diagnostic){
  const detector=new Landing(config,{diagnostic})
  const {ticks,dy,at}=path(link)
  const origin=config.support(link.from).point
  if(!origin)return 'held'
  let prev=origin
  const start={...link.from,point:origin}
  for(let k=1;k<=ticks+12;k++){
    const seconds=k*.5,f=Math.max(0,Math.min(1,(k-6)/ticks))
    const next=link.kind==='elevator'?origin:at(f)
    const delta=[next[0]-prev[0],next[2]-prev[2]]
    const h=mode==='flat'?0:mode==='opposite'?-dy*f:dy*f
    const direction=Math.abs(h)>=1.5&&f<1?Math.sign(h):0
    const liftDirection=link.kind==='elevator'&&mode!=='noLift'&&f>.6?direction:0
    const gap=mode==='drop'&&f>=.6
    const e={updated:true,seconds,baseSeconds:0,pressureSeconds:gap?null:seconds,
      heightM:gap?null:h,direction,liftDirection,pressureReady:!gap,
      liftEvents:liftDirection?[{direction:liftDirection,decisionTime:seconds,deliveredMs:seconds*1000}]:[]}
    const packet={ms:k*500,delta,motion:Math.hypot(...delta)>.001?'moving':'stopped'}
    // Only the origin can seed a hypothesis. No position from the simulated
    // flight is provided to the decision as an absolute location.
    const q=detector.step(start,packet,e)
    if(q.state==='arrived'){
      if(q.end.floor!==link.to.floor)return 'wrongFloor'
      if(flat(q.end.point,link.to.point)>3)return 'wrongDoor'
      if(q.link.kind!==link.kind)return 'wrongKind'
      return 'hit'
    }
    prev=next
  }
  return 'held'
}
export function exercise(places){
  const out={}
  const count=k=>out[k]=(out[k]??0)+1
  const configs=new Map(places.map(x=>[x.compare.key,x.compare]))
  for(const [key,config] of configs)for(const link of config.links){
    const name=key+'_'+link.kind
    count('directions')
    for(const [mode,diagnostic] of [['strict',false],['diagnostic',true],['flat',false],
          ['opposite',false],['drop',false],...(link.kind==='elevator'?[['noLift',false]]:[])]){
      const result=trial(config,link,mode,diagnostic)
      count(mode+'_'+result)
      if(mode==='strict'||mode==='diagnostic')count(name+'_'+mode+'_'+result)
    }
  }
  return out
}

// Independent of the idealized test above. Send raw Android-style samples
// through the same subscription and inspect only the rendered status.
export async function sensorExercise(places,openGps,emit,ui,token){
  const out={deviceTrials:0,devicePending:0,deviceLanding:0,deviceFalse:0,deviceStill:0}
  const configs=new Map(places.map(x=>[x.compare.key,x.compare]))
  for(const [key,config] of configs){
    const link=config.links.find(l=>l.kind==='stairs'&&l.directionKnown&&!l.simulationOnly)
    if(!link)continue
    const a=link.from.point,b=link.to.point
    const yaw=(Math.atan2(b[2]-a[2],b[0]-a[0])*180/Math.PI+360)%360
    const duration=Math.max(5,Math.ceil(flat(a,b)/1.1))
    for(const climb of [true,false]){
      out.deviceTrials++
      const mock={station:key,p:a,receive(){return true},tick(){},get plan(){throw Error('Route read')}}
      const cfg={...config,floor:link.from.floor,open:at=>config.open(at??link.from)}
      const sub=openGps(mock,'synthetic',false,()=>{},cfg)
      await Promise.resolve()
      if(!ui())throw Error('Sensor comparison unavailable')
      ui().querySelector('button').click()
      const dialog=document.querySelector('dialog[open]')
      dialog.querySelector('input').value=String(yaw)
      dialog.querySelector('form').requestSubmit()
      const k=token()
      let pending=false,landed=false,last='',foreign=false
      for(let i=1;i<=10*(duration+10);i++){
        const rows=[]
        for(let j=i*4-3;j<=i*4;j++){
          const t=j/40,ns=j*25e6
          const u=Math.min(1,Math.max(0,(t-4)/duration))
          const aZ=9.81+(u>0&&u<1?1.6*Math.sin(2*Math.PI*t*1.8):0)
          const p=1e5*Math.exp(-(climb?u:0)*(b[1]-a[1])/8434.5)
          for(const [id,v] of [['acc',[0,0,aZ]],['gyro',[0,0,0]],['rotation',[0,0,0,1]],['baro',[p]]])
            rows.push([ns,ns,id,v])
        }
        emit('motion',{token:k,kind:'batch',untilNs:i*1e8,rows})
        if(!ui())throw Error('Sensor session dropped')
        last=ui().querySelector('span').textContent
        pending ||= last.includes('층 이동 확인 중')
        landed ||= last.includes('센서 '+link.to.floor+' ·')
        foreign ||= /^센서 (G|B\d+|\d+F) ·/.test(last)&&!last.includes('센서 '+link.from.floor+' ·')
      }
      if(climb){
        if(pending)out.devicePending++
        if(landed&&last.includes('센서 '+link.to.floor+' ·'))out.deviceLanding++
        out[key+'_screenReached']=+landed
        for(const [state,caption] of Object.entries({unsupported:'시설 정보 부족',pending:'층 이동 확인 중',
            lost:'출발층 재설정 필요',unresolved:'위치 미확정',blocked:'이동 차단'}))
          if(last.includes(caption))out[key+'_'+state]=1
      }else{
        if(foreign)out.deviceFalse++
        out.deviceStill++
      }
      sub.close()
    }
  }
  return out
}
