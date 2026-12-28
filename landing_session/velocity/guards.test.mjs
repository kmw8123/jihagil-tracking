import {test} from 'node:test'
import assert from 'node:assert/strict'
import {calibrate} from '../shortening.mjs'
import {allowance,ContextMotion} from './context.mjs'

function prior(){
  const e={seconds:3,walking:true,direction:-1,heightM:-2,pressureReady:true}
  const c={active:true,entered:true,link:{kind:'stairs',directionKnown:true},
    run:10,dy:-4,y:0,sign:-1,path:[{x:1,z:0}],along:6.5}
  return {e,result:{state:'pending'},candidates:[c,{...c,calibration:{factor:1,raw:6.5,used:6.5,previous:.8}}]}
}
test('An existing correction can engage on this very sample',()=>{
  const p=prior()
  const c=p.candidates[1]
  assert.equal(c.calibration.factor,1)
  assert.equal(allowance(p),null)
  const out=calibrate(c,p.e,2.2,[.3,0])
  assert(c.calibration.factor<1)
  assert.equal(out[0],0)
})
test('The optional limit can never advance, rotate or reverse a displacement',()=>{
  for(const step of [[.3,.4],[.1,.8],[1,.2],[-.5,.1],[0,0]]){
    const sensor={step:b=>b.seconds*2%1?null:{ms:b.seconds*1000,delta:step,motion:'moving'}}
    const tracker=new ContextMotion(sensor,{version:1,reduce:[.6,.4]},true)
    let r
    for(let j=1;j<=14;j++){
      const t=j/4
      r=tracker.step({seconds:t,pressure:[[t,1000*Math.exp(t*.4/8434.5)]]})
      if(t===3){
        const p=prior()
        p.candidates.pop()
        tracker.observe(p)
      }
    }
    assert(Math.hypot(...r.delta)<=Math.hypot(...step))
    assert(Math.abs(step[0]*r.delta[1]-step[1]*r.delta[0])<1e-10)
    assert(step[0]*r.delta[0]+step[1]*r.delta[1]>=0)
    if(step[0]<=0)assert.deepEqual(r.delta,step)
    else assert(Math.abs(r.delta[0]-Math.max(0,step[0]-.3))<.0000001)
  }
})
