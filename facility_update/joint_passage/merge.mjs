import assert from 'node:assert/strict'
import {load,save} from '../gate_timing/audit.mjs'
import {combine,stamp,dir,check} from './run.mjs'

export function interaction(table){
  const z={baseline:0,gate:0,lift:0,joint:0,gained:0,lost:0,onlyTogether:0,neededBoth:0,missedByJoint:0,
    gateWonButJointLost:0,liftWonButJointLost:0,bothImprovements:0,gainedOverGate:0,lostVsGate:0,
    gainedOverLift:0,lostVsLift:0,excess:0}
  for(const [id,n] of Object.entries(table)){
    assert.match(id,/^[01]{4}$/)
    const [b,g,l,j]=id.split('').map(Number)
    z.baseline+=b*n;z.gate+=g*n;z.lift+=l*n;z.joint+=j*n
    if(!b&&j)z.gained+=n
    if(b&&!j)z.lost+=n
    if(!b&&!g&&!l&&j)z.onlyTogether+=n
    if(b&&!g&&!l&&j)z.neededBoth+=n
    if((g||l)&&!j)z.missedByJoint+=n
    if(!b&&g&&!j)z.gateWonButJointLost+=n
    if(!b&&l&&!j)z.liftWonButJointLost+=n
    if(!b&&g&&l)z.bothImprovements+=n
    if(!g&&j)z.gainedOverGate+=n
    if(g&&!j)z.lostVsGate+=n
    if(!l&&j)z.gainedOverLift+=n
    if(l&&!j)z.lostVsLift+=n
    z.excess+=n*(j-g-l+b)
  }
  assert.equal(z.excess,z.joint-z.gate-z.lift+z.baseline)
  assert.equal(z.joint,z.baseline+z.gained-z.lost)
  assert.equal(z.joint,z.gate+z.gainedOverGate-z.lostVsGate)
  assert.equal(z.joint,z.lift+z.gainedOverLift-z.lostVsLift)
  return z
}

function compact(b){
  check(b)
  const {devices,...rest}=b
  rest.contrasts=Object.fromEntries(Object.entries(b.jointHits).map(([key,arr])=>[key,interaction(arr)]))
  return rest
}
export function merge(tag){
  if(!['base','fresh'].includes(tag))throw Error('Unexpected seed family')
  const code=stamp(),groups={},positions={},sites={},all={},directions={}
  const lift=load('../lift_distance/'+tag+'.json')
  const old=load('../gate_memory/summary.json').results[tag]
  for(let i=0;i<6;i++){
    const p=load(dir+'part'+i+'.json')
    assert.ok(p.i===i&&p.synthetic&&!p.fieldVerified)
    assert.deepEqual(p.code,code)
    for(const [k,g] of Object.entries(p.results[tag])){
      const q=groups[k]??={}
      for(const [pos,b] of Object.entries(g)){
        const {devices,...rec}=b
        for(const r of [q[pos]??={},sites[k.split('_')[0]]??={},positions[pos]??={},all])combine(r,rec)
        for(const [id,d] of Object.entries(devices)){
          const {way,...t}=d
          const key=k+'/'+id
          const v=(directions[pos]??={})[key]??={way}
          assert.equal(v.way,way)
          combine(v,t)
        }
      }
    }
  }
  for(const [k,g] of Object.entries(groups))for(const [pos,b] of Object.entries(g)){
    assert.deepEqual(b.lift.t,lift.groups[k][pos].trial.total)
    assert.deepEqual(b.baseline.t,lift.groups[k][pos].base.total)
    check(b)
  }
  for(const [pos,r] of Object.entries(positions)){
    assert.equal(Object.keys(directions[pos]).length,46)
    for(const [k,v] of Object.entries(directions[pos])){
      const d=lift.devices[pos][k]
      assert.equal(v.way,d.way)
      assert.deepEqual(v.lift,d.trial)
      assert.deepEqual(v.baseline,d.base)
    }
    assert.equal(r.controls.attempts,452)
    assert.deepEqual(r.baseline.t,old.pos[pos].before.t)
    assert.deepEqual(r.gate.t,old.pos[pos].after.t)
    assert.equal(r.joint.t.points,171076)
    assert.equal(r.joint.t.rides,645)
    assert.equal(r.joint.t.runs,281)
    assert.equal(r.activity.direct,30)
    positions[pos]=compact(r)
  }
  for(const [k,v] of Object.entries(sites))sites[k]=compact(v)
  for(const [k,v] of Object.entries(all.avoids)){
    assert.equal(v.joint.n+v.skip,30)
    assert.deepEqual(old.all.avoids[k].before,v.baseline)
    assert.deepEqual(old.all.avoids[k].after,v.gate)
  }
  assert.equal(all.joint.t.points,342152)
  assert.equal(all.activity.direct,60)
  return {tag,code,synthetic:true,fieldVerified:false,groups,positions,sites,directions,all:compact(all)}
}
if(process.argv.includes('--joint-report')){
  for(const tag of ['base','fresh']){
    const r=merge(tag)
    save(dir+tag+'.json',r)
    console.log(tag,r.all.contrasts.hit5,r.all.contrasts.ride)
  }
}
