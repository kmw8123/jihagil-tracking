import {test} from 'node:test'
import assert from 'node:assert/strict'
import {Axis} from './axis.mjs'
import {Landing} from '../landing_session/landing.mjs'

function sample(axis,t,x=0,start=1){
  const s=t/4
  return axis.update({seconds:s,gravity:[[s,0,0,9.81]],accel:[[s,x,0,9.81+start]],gyro:[[s,0,0,0]]})
}
test('only quiet motion along gravity emits a signed pulse',()=>{
  const a=new Axis()
  assert.equal(sample(a,1),null)
  assert.deepEqual(sample(a,2),{quiet:true,signed:1})
  sample(a,3,1);assert.deepEqual(sample(a,4,1),{quiet:false,signed:0})
  sample(a,5,0,-1);assert.deepEqual(sample(a,6,0,-1),{quiet:true,signed:-1})
  sample(a,7,0,-1);assert.deepEqual(sample(a,8),{quiet:false,signed:0})
  a.update({seconds:2.25});assert.deepEqual(sample(a,10),{quiet:false,signed:0})
  assert.throws(()=>a.update({seconds:3,gyro:[],accel:[],gravity:[]}))
})
function trial(mode){
  const from={point:[0,0,0],floor:'G',paid:false}
  const link=h=>({kind:'elevator',from,to:{point:[0,h,0],floor:h===4?'1F':'2F',paid:false},
     points:[from.point,[0,h,0]],provenance:'documented',directionKnown:true})
  const links=[link(4)]
  if(mode==='twoFloors')links.push(link(8))
  const config={links,support:end=>({grounded:true,roundTrip:true,point:end.point})}
  const d=new Landing(config)
  for(let i=1;i<=40;i++){
    const seconds=i/2,ms=seconds*1e3,progress=Math.min(1,Math.max(0,(i-10)/16))
    const boost=i>10&&i<=13,brake=i>=24&&i<=26
    const signed=boost?1:brake?-1:0
    const e={updated:true,seconds,baseSeconds:1.5,pressureSeconds:seconds,heightM:4*progress,
      pressureReady:true,walking:mode==='walking'&&i===15,
      axis:{quiet:!(mode==='rotate'&&i===20),signed:mode==='brakeMissing'&&brake?0:signed},
      direction:progress>=.4&&progress<1?1:0,liftDirection:0,liftEvents:[]}
    if(mode==='baseline')delete e.axis
    if(mode==='missing'&&i===20)e.pressureReady=false
    if(mode!=='noAlarm'&&i===24){
      e.liftDirection=1
      e.liftEvents=[{direction:1,decisionTime:seconds,deliveredMs:ms}]
    }
    const status=d.step({...from,usable:true},{ms,delta:[signed?.4:0,0],motion:signed?'moving':'stopped'},e)
    if(status.state==='arrived')return status
  }
}
test('keep the doorway hypothesis through start and braking acceleration',()=>{
  assert.equal(trial('baseline'),undefined)
  const q=trial('quiet')
  assert(q.shaftHold)
  assert.equal(q.end.floor,'1F')
})
test('movement, ambiguous stop, missing data and incomplete evidence cannot rescue a lift',()=>{
  for(const mode of ['walking','rotate','twoFloors','missing','noAlarm','brakeMissing'])
    assert.equal(trial(mode),undefined,mode)
})
