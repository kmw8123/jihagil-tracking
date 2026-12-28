import {test} from 'node:test'
import assert from 'node:assert/strict'
import {calibrate} from './shortening.mjs'
const make=()=>({sign:-1,run:15,dy:-5,path:[{x:1,z:0}],
  calibration:{raw:0,used:0,factor:1,previous:null}})
const down={walking:true,direction:-1}

test('pressure and walking can only shorten forward displacement',()=>{
  const c=make()
  let sum=0
  for(let i=1;i<=30;i++){
    const [dx,dz]=calibrate(c,down,5*(i-.5)/30,[.62,.01])
    assert.equal(dz,.01)
    assert(dx>=0&&dx<=.62)
    sum+=dx
  }
  assert(Math.abs(sum-15)<1e-8)
  for(const delta of [[0,0],[-.25,.07],[0,1]])assert.deepEqual(calibrate(c,down,5,delta),delta)
})
test('a height spike alone, missing gait and a wrong sign cannot supply movement',()=>{
  for(const mode of ['pressure','gait','opposite','tooSlow']){
    const c=make()
    for(let i=1;i<=30;i++){
      const e={walking:mode!=='gait',direction:mode==='opposite'?1:-1}
      const h=mode==='pressure'?(i===16?2.5:0):5*(i-.5)/30
      const request=[mode==='tooSlow'?1:.62,0]
      const out=calibrate(c,e,h,request)
      assert(Math.abs(out[0]-request[0])<1e-9)
      assert.equal(c.calibration.factor,1)
    }
  }
})
