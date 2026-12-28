import assert from 'node:assert/strict'
import {stamp} from './run.mjs'
import {load,save} from '../gate_timing/audit.mjs'
import {sum} from '../direction_audit/run.mjs'

function add(z,b){
  for(const k of ['before','after']){
    const v=z[k]??={t:{},fare:{}}
    sum(v.t,b[k].t)
    sum(v.fare,b[k].fare)
  }
  sum(z.delta??={},b.delta)
  for(const [name,v] of Object.entries(b.avoids)){
    const m=(z.avoids??={})[name]??={before:{},after:{},skip:0}
    m.skip+=v.skip
    for(const k of ['before','after'])sum(m[k],v[k])
  }
}
export function merge(){
  const code=stamp(),output={code,results:{},fieldVerified:false,synthetic:true}
  const old=load('summary.json')
  for(let i=0;i<6;i++){
    const p=load('../gate_memory/part'+i+'.json')
    assert.equal(i,p.i)
    assert.deepEqual(code,p.code)
    assert.ok(p.synthetic&&!p.fieldVerified)
    for(const [tag,b] of Object.entries(p.results)){
      const d=output.results[tag]??={all:{},groups:{},pos:{}}
      for(const [k,g] of Object.entries(b))for(const [pos,z] of Object.entries(g)){
        for(const w of [d.all,d.groups[k]??={},d.pos[pos]??={}])add(w,z)
      }
    }
  }
  for(const [tag,d] of Object.entries(output.results)){
    const ref=old.results[tag]
    assert.equal(d.all.before.fare.zoneRestored,ref.all.total.restoredTicks)
    assert.equal(d.all.before.fare.zone,ref.all.total.ticks)
    for(const [pos,z] of Object.entries(d.pos)){
      const {before:a,after:b,delta:v}=z
      assert.equal(a.t.runs,281)
      assert.equal(a.t.points,171076)
      assert.equal(a.t.points,b.t.points)
      assert.equal(b.t.hit5-a.t.hit5,v.gained-v.lost)
      assert.equal(b.t.runs,v.better+v.worse+v.same)
      for(const k of ['before','after']){
        const {t,fare}=z[k]
        assert.equal(t.runs,t.gate+(fare.missed??0)+t.gateWrong)
        assert.equal(t.gate,fare.correct)
        assert.equal(fare.zone,fare.lead+fare.lag)
        assert.equal(t.rides,645)
        assert.equal(t.onTime,t.correct5s)
        assert.equal(t.dropped,t.recovered+t.open)
      }
      console.log(tag,pos,v.offered,v.gained,v.lost,b.t.hit3-a.t.hit3,b.fare.zone-a.fare.zone)
    }
    for(const q of Object.values(d.all.avoids)){
      assert.equal(q.before.n,q.after.n)
      assert.equal(q.before.n+q.skip,Object.keys(d.groups).reduce((n,k)=>n+Math.ceil(d.groups[k].before.t.runs/20),0))
    }
  }
  return output
}
if(process.argv.includes('--memory-total'))save('../gate_memory/summary.json',merge())
