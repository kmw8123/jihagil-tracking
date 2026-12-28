import {Bridge,Comparator,planarUnit} from './receiver.mjs'
import {levelCode} from '../station_system/tracking.mjs'
import {decorate} from '../landing_session/walk.mjs'
import {Axis} from './axis.mjs'

// All test UI, location callbacks and state disappear with the original GPS
// subscription. No reference from the estimator back to the GPS walker.
const ids={gangnam:'st-0222',ddp:'st-0205',wangsimni:'st-0208'}
export function comparison(token,config,model,project,view,host=window){
  const station=ids[config.key]
  const native=host.StationMotion
  if(!station||!native||!Number.isInteger(levelCode(config.floor)))return ()=>{}
  let closed=false,asked=false,bridge=null,ready=false,fixes=null
  function close(){
    if(closed)return
    closed=true
    host.removeEventListener('station-location',gps)
    host.removeEventListener('station-motion',motion)
    host.document.removeEventListener('visibilitychange',hide)
    const stop=asked&&!bridge?.closed
    bridge?.end()
    fixes=null
    view.close()
    if(stop)native.stop(token)
  }
  function hide(){if(host.document.hidden)close()}
  function start(angle){
    if(closed||!ready||asked||!Number.isFinite(angle)||angle<0||angle>=360)return
    asked=true
    try{
      const heading=angle*Math.PI/180
      const local=config.open()
      const unit=planarUnit(station,local.point,{name:config.floor,code:levelCode(config.floor)},local)
      const {pace,weights,vertical,locomotion}=model()
      bridge=new Bridge({token,station,create:()=>({heading,unit,pace,weights}),
        decorate:vertical&&config.links?(walk,s)=>decorate(walk,s,config,vertical,
          {locomotion,policy:locomotion?'bothEnds':'baseline',stride:!!locomotion,
            axis:locomotion?new Axis():null}):undefined})
      fixes=new Comparator(token,(lat,lon)=>project(config.key,lat,lon))
      native.start(token)
    }catch{close()}
  }
  function gps({detail:q}){
    if(closed||!q||q.token!==token)return
    if(!ready&&(q.status==='GPS 위치를 찾고 있어요'||q.fix)){
      ready=true
      view.offer(start,close)
    }
    if(q.fix&&bridge?.running)fixes.observe(q)
  }
  function motion({detail:q}){
    if(closed||!bridge||!q||q.token!==token)return
    try{
      const rows=bridge.accept(q)
      if(bridge.closed){close();return}
      for(const row of rows){
        const remote=host.document.documentElement.dataset.walkTest==='true'
        view.show({ms:row.ms,status:row.status,...(row.reason?{reason:row.reason}:{}),level:row.status==='mapped'?row.floor:null,
                   separation:fixes.difference(row,remote)})
      }
    }catch{
      // The bridge has discarded the invalid stream. Release the native side too.
      if(bridge.closed)native.stop(token)
      close()
    }
  }
  host.addEventListener('station-location',gps)
  host.addEventListener('station-motion',motion)
  host.document.addEventListener('visibilitychange',hide)
  return close
}
