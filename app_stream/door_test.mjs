// A signed trapezoidal vertical motion without any synthetic x/z walking.
// Only the independent scorer receives ground truth. App clock at 100 ms.
export function verticalSamples(height,suppressPressure=false){
  const ramp=1.5
  const duration=Math.max(7,Math.ceil(Math.abs(height)/1.1+ramp))
  const accel=height/(ramp*(duration-ramp))
  const events=[]
  for(let i=1;i<=10*(duration+20);i++){
    const rows=[]
    for(let j=4*i-3;j<=4*i;j++){
      const ns=25e6*j
      const t=ns/1e9-8,b=Math.min(duration,Math.max(0,t))
      const rate=t<0||t>=duration?0:t<ramp?accel:t>=duration-ramp?-accel:0
      const h=b<ramp?.5*accel*b*b:b>duration-ramp?
        height-.5*accel*(duration-b)**2:accel*ramp*(b-.5*ramp)
      for(const [name,values] of [['acc',[0,0,9.81+rate]],['gyro',[0,0,0]],
        ['rotation',[0,0,0,1]],['baro',[1e5*Math.exp(-(suppressPressure?0:h)/8434.5)]]])
        rows.push([ns,ns,name,values])
    }
    events.push({kind:'batch',untilNs:i*1e8,rows})
  }
  return {events,arrival:8+duration}
}

export async function elevatorScreens(places,openGps,emit,ui,token){
  const cfg=places.find(p=>p.compare.key==='gangnam').compare
  const doors=cfg.links.filter(l=>l.observationOnly&&!l.routeEligible)
  if(doors.length!==4)throw Error('Landing proof missing')
  const stats={liftTrials:0,liftHit:0,liftEarly:0,liftFlat:0,liftFalse:0,liftNeverPending:0,liftLost:0}
  for(const link of doors)for(const flat of [false,true]){
    const start=link.from,end=link.to
    const {events,arrival}=verticalSamples(end.point[1]-start.point[1],flat)
    const mock={station:cfg.key,p:start.point,receive(){return true},tick(){},get plan(){throw Error('Route exposed')}}
    const sub=openGps(mock,'synthetic',false,()=>{},{...cfg,floor:start.floor,open:at=>cfg.open(at??start)})
    await Promise.resolve()
    if(!ui())throw Error('Comparison UI unavailable')
    ui().querySelector('button').click()
    const dialog=document.querySelector('dialog[open]')
    dialog.querySelector('input').value='0'
    dialog.querySelector('form').requestSubmit()
    const id=token()
    let last='',wrong=false,early=false,pending=false,lost=false
    for(const event of events){
      emit('motion',{token:id,...event})
      if(!ui())throw Error('Premature motion session closure')
      last=ui().querySelector('span').textContent
      const arrived=last.includes('센서 '+end.floor+' ·')
      const foreign=/^센서 (G|B\d+|\d+F) ·/.test(last)&&!last.includes('센서 '+start.floor+' ·')
      if(foreign&&(flat||!arrived))wrong=true
      if(arrived&&event.untilNs/1e9<arrival)early=true
      pending ||= last.includes('층 이동 확인 중')
      lost ||= last.includes('재설정 필요')
    }
    if(flat)stats.liftFlat++
    else{
      stats.liftTrials++
      if(last.includes('센서 '+end.floor+' ·')&&!wrong&&!early)stats.liftHit++
      if(early)stats.liftEarly++
      if(!pending)stats.liftNeverPending++
      if(lost)stats.liftLost++
    }
    if(wrong)stats.liftFalse++
    sub.close()
    if(ui())throw Error('Leaked elevator UI')
  }
  return stats
}
