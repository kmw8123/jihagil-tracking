import assert from 'node:assert/strict'
import test from 'node:test'
import {LiftInput,Stop,methods} from './input.mjs'
import {Probe} from './probe.mjs'

const permissions={'1':'here','-1':'there'}
const baro=h=>1000*Math.exp(-h/8434.5)
const still=p=>Math.hypot(...p.delta)<1e-8
function tick(i,h,v=.16,axis=0){
  const pressure=baro(h)
  const b=[9.81+axis*.70,.07,.08,pressure]
  return {ms:500*(i+1),delta:[v,0],motion:'moving',axis:{quiet:true,signed:axis},
    pressure,bins:[b,b.slice()]}
}
function trip(d){
  return [0,0,0,0,0,0,.5,1,1.5,2,2.5,3,3.5,4,4,4,4,4].map(
    (h,i)=>tick(i,h*d,.16,i===6?d:i===13?-d:0))
}
function replay(rows,permits=()=>permissions){
  const f=new LiftInput()
  return rows.map((r,i)=>f.step(r,permits(i)))
}
function signs(rows,key){
  const monitor=new Stop()
  return rows.map(r=>monitor.step(r.packets[key]))
}

test('causal, pressure preserving, two directions',()=>{
  for(const d of [1,-1]){
    const rows=trip(d),before=structuredClone(rows)
    const out=replay(rows)
    assert.deepEqual(rows,before)
    for(const [i,r] of out.entries()){
      assert.deepEqual(out.slice(0,i+1),replay(rows.slice(0,i+1)))
      for(const x of Object.values(r.packets)){
        assert.equal(x.ms,500*i)
        assert.equal(x.pressure,rows[i].pressure)
        assert.ok(still(x)||x.delta[0]===.16)
      }
    }
    assert.ok(out.some(r=>r.departure===d))
    assert.ok(out.some(r=>r.brake===d))
    assert.deepEqual(signs(out,'pulse').map(a=>a[1]).filter(Boolean),[d])
    assert.ok(signs(out,'walk').every(a=>!a[0]))
  }
})

test('no license or no pressure gives unmodified movement',()=>{
  const rows=trip(-1)
  for(const out of [replay(rows,()=>({})),replay(rows,()=>({1:'same',[-1]:'same'})),
      replay(rows.map(x=>({...x,pressure:null})))])
    for(const o of out)for(const name of methods)
      assert.deepEqual(o.packets[name].delta,[.16,0])
  assert.ok(replay(rows,()=>({1:'up'})).slice(0,13).every(r=>!still(r.packets.pulse)))
})

test('changed entry, reversal, sudden walk and lost sensor break the hold',()=>{
  const rows=trip(1)
  assert.ok(still(replay(rows)[10].packets.pulse))
  const door=i=>i===10?{1:'elsewhere'}:permissions
  assert.ok(!still(replay(rows,door)[10].packets.pulse))
  for(const x of [tick(10,0),tick(10,2.5,.55),{...tick(10,2.5),pressure:null}]){
    const trial=rows.slice()
    trial[10]=x
    assert.ok(!still(replay(trial)[10].packets.pulse))
  }
  const invalid=rows.slice()
  invalid[10]={...tick(10,2.5,0),motion:'missing'}
  assert.equal(replay(invalid)[10].packets.pulse.pressure,null)
})

test('rest without barometric change times out, pressure alone can fool relaxed branch',()=>{
  const flat=replay(Array.from({length:15},(_,i)=>tick(i,0,.16,i===1?1:0)))
  assert.ok(!still(flat[9].packets.pulse))
  const quiet=replay(trip(1).map((x,i)=>tick(i,-8434.5*Math.log(x.pressure/1000))))
  assert.ok(signs(quiet,'quiet').some(r=>r[1]===1))
  assert.ok(!signs(quiet,'pulse').some(r=>r[1]))
})

test('nonzero step, missing pressure and short run cannot be settled',()=>{
  for(const broken of [[.01,0],null]){
    const monitor=new Stop()
    const reports=[0,1,2,3,4,4,4,4].map((h,i)=>monitor.step({
      pressure:i===4&&broken===null?null:baro(h),delta:i===4&&broken?broken:[0,0]}))
    assert.ok(!reports.some(x=>x[1]))
  }
  assert.throws(()=>new LiftInput().step(tick(1,0)))
  assert.throws(()=>new LiftInput().step({...tick(0,0),delta:[NaN,0]}))
  assert.throws(()=>new LiftInput().step(tick(0,0,1.)))
})

function portal(d){
  const n=(y,id)=>({id,floor:id,paid:false,point:[0,y,0]})
  const a=n(0,0),b=n(4*d,1)
  const lift={kind:'elevator',a,b,link:{kind:'elevator',from:a,to:b,directionId:'x',
    directionKnown:true,eligible:true}}
  const graph={at:()=>[a],next:p=>p===a?[lift]:[]}
  return [{origins:[{graph,origin:a,prior:{angle_rad:.25,speed_log:.10}}]}]
}

test('app filter needs the correct height and uninterrupted stop',()=>{
  for(const d of [1,-1]){
    function emit(method,sign,scale=1){
      const p=new Probe(portal(sign))
      return replay(trip(d)).map(r=>{
        const x=r.packets[method]
        return p.step({...x,pressure:baro(-scale*8434.5*Math.log(x.pressure/1000))})[0]
      }).filter(Boolean)
    }
    assert.deepEqual(emit('pulse',d),[d===1?1:2])
    assert.deepEqual(emit('pulse',-d),[])
    assert.deepEqual(emit('pulse',d,.5),[])
    assert.deepEqual(emit('walk',d),[])
  }
})
