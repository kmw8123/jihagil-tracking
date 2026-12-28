import {test} from 'node:test'
import assert from 'node:assert/strict'
import {ContextMotion,allowance} from './context.mjs'
function fixture(){
  return {e:{seconds:3,heightM:-2,direction:-1,pressureReady:true,walking:true},result:{state:'pending'},
    candidates:[{link:{kind:'stairs',directionKnown:true},active:true,entered:true,path:[{x:1,z:0}],
      run:10,dy:-5,along:5.25,y:0,sign:-1}]}
}
test('A second correction needs one grounded stair, same height direction and remaining overshoot',()=>{
  const before=fixture()
  assert(Math.abs(allowance(before).margin-.05)<1e-8)
  for(const patch of [a=>{a.result.state='arrived'},a=>{a.e.pressureReady=false},a=>{a.e.walking=false},
    a=>{a.e.direction=1},a=>{a.candidates[0].active=false},a=>{a.candidates[0].entered=false},
    a=>{a.candidates[0].path.push({})},a=>{a.candidates[0].along=4.5},
    a=>{a.candidates[0].link.kind='elevator'},a=>{a.candidates[0].link.kind='escalator'},
    a=>{a.candidates[0].link.directionKnown=false},a=>{a.candidates[0].link.provenance='inferred'},
    a=>{a.candidates[0].link.simulationOnly=true},a=>a.candidates.push(fixture().candidates[0]),
    a=>a.candidates.push({...a.candidates[0],calibration:{factor:1,previous:.8}}),
    a=>a.candidates.push({...a.candidates[0],calibration:{factor:.9}})]){
    const row=fixture()
    patch(row)
    assert.equal(allowance(row),null)
  }
})
test('Keep direction, clamp the adjustment and expire it after one publication',()=>{
  function run(delta,when=3){
    const sensor={step:({seconds})=>seconds*2%1?null:{delta,motion:'moving',ms:seconds*1000}}
    const c=new ContextMotion(sensor,{version:1,reduce:[.5,.5]})
    const rows=[]
    for(let k=1;k<=16;k++){
      const t=k/4
      const q=c.step({seconds:t,pressure:[[t,1000*Math.exp(t*.3/8434.5)]]})
      if(q)rows.push(q.delta)
      if(t===3){
        const prev=fixture()
        prev.e.seconds=when
        c.observe(prev)
      }
    }
    return rows
  }
  const rows=run([.3,.4])
  assert.deepEqual(rows[5],[.3,.4])
  assert(Math.abs(rows[6][0]-.27)<1e-9&&Math.abs(rows[6][1]-.36)<1e-9)
  assert.deepEqual(rows[7],[.3,.4])
  assert.deepEqual(run([-.3,0])[6],[-.3,0])
  assert.deepEqual(run([.3,0],2)[6],[.3,0])
})
