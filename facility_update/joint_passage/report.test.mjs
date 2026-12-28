import test from 'node:test'
import assert from 'node:assert/strict'
import {load} from '../gate_timing/audit.mjs'
import {merge} from './merge.mjs'

test('the three reference arms and each facility direction remain reproducible',()=>{
  for(const tag of ['base','fresh']){
    const data=merge(tag),a=data.all
    assert.deepEqual(data,load('../joint_passage/'+tag+'.json'))
    assert.ok(data.synthetic&&!data.fieldVerified)
    assert.equal(a.joint.t.runs,562)
    assert.equal(a.joint.t.absent,16706)
    assert.equal(a.joint.t.wrongFloor+a.joint.t.both,tag==='base'?169:149)
    assert.equal(a.contrasts.hit5.onlyTogether,tag==='base'?2:187)
    assert.equal(a.contrasts.hit5.excess,tag==='base'?-3:187)
    assert.equal(a.contrasts.ride.lostVsLift,0)
    assert.equal(a.contrasts.ride.lostVsGate,0)
    assert.equal(a.joint.t.gateWrong,a.baseline.t.gateWrong)
    for(const key of ['flat','pulse','reverseHeight','reversal','reverseApproach','noExit','partial'])
      assert.equal(a.controls[key],0)
    assert.ok(a.controls.reverseExit>0)
    assert.equal(a.joint.t.hit5,a.contrasts.legal.joint+a.joint.fare.zoneNear)
    assert.ok(a.joint.t.jumps>a.baseline.t.jumps)
    assert.ok(data.positions.centre.panel.combined.hit5<data.positions.centre.joint.t.hit5)
    for(const v of Object.values(a.avoids))assert.equal(v.joint.falseGate,v.baseline.falseGate)
  }
})
