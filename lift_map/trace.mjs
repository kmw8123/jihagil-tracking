// Describe pending decisions, without changing the map or comparing candidates.
import {readFileSync} from 'node:fs'
import {MapLift} from './adapter.mjs'

const source={update(ms,batch){return batch.events}}
const scores={}
for(const row of JSON.parse(readFileSync(0,'utf8')).activities.filter(q=>q.direction)){
 const d=row.direction,id='single',at=Math.max(2,row.ticks-4)
 const from={floor:'1F',point:[0,0,0]},to={floor:d===1?'2F':'B1',point:[8,d*4,0]}
 const start={...from,id,paid:false}
 const link={from,to,id,paid:false,approachable:()=>true,arrival:()=>({...to,id,paid:false})}
 const session=new MapLift([link],source)
 const active=()=>session.armed??session.bridge.armed
 let previousActive=0,opened=false,atArm=0,earlier=0,other=0
 const state={}
 for(let i=0;i<row.ticks;i++){
  const ms=i*500
  const pos=i<at?[0,0,1]:[8,0,d>0?2:-1]
  const events=row.events.filter(v=>v[0]===i).map(([_,direction,height])=>({direction,height}))
  const before=active()
  if(i>=at&&before?.direction===d&&ms-before.ms>4000)state.expiredDuringFix=true
  const result=session.advance(start,ms,ms,pos,{events,
     independent:{source:'external-position',ms,position:[...pos]}})
  if(result){opened=true;break}
  if(active()?.direction===d){
    if(i<=at)previousActive++
    if(i===at)atArm++
  }
  if(events.some(q=>q.direction===d)&&i<=at)earlier++
  if(events.some(q=>q.direction!==d))other++
 }
 const expected=row.events.filter(v=>v[1]===d)
 const reason=opened?'arrived':!row.events.length?'no_alarm':!expected.length?'only_opposite':
   !earlier?'arrival_before_alarm':state.expiredDuringFix?'expired_at_confirmation':
   !atArm&&previousActive?'disarmed_by_arrival':
   !previousActive?'never_armed':other?'reversal':'stopped_before_confirmation'
 scores[reason]=(scores[reason]??0)+1
}
console.log(JSON.stringify(scores))
