import assert from 'node:assert/strict'
import {sum} from '../direction_audit/run.mjs'
import {load,fingerprint,save,names} from './run.mjs'
import {get} from '../lift_history/run.mjs'

function add(r,obj){
  for(const name of names){
    const rec=r[name]??={total:{},effects:{}}
    for(const k of ['total','effects'])sum(rec[k],obj[name][k])
  }
  for(const k of ['recovered','all']){
    const dest=r[k]??={}
    for(const [attr,d] of Object.entries(obj[k]??{}))sum(dest[attr]??={},d)
  }
}

function validate(z,prior){
  const o=z.original.total
  assert.deepEqual(o,prior)
  assert.equal(z.all.jumps.large??0,o.jumps)
  const n=z.all.ticks.wrongXY??0
  assert.equal(n,o.wrongXY)
  for(const k of ['all','recovered']){
    const records=z[k]
    if(!records.ticks)continue
    for(const arg of ['direction','shape','rank','since'])
      assert.equal(Object.values(records[arg]).reduce((a,b)=>a+b,0),records.ticks.wrongXY??0)
  }
  for(const name of names){
    const {total:t,effects:e}=z[name]
    assert.equal(t.points,t.hit5+t.missed+t.absent+t.wrongXY+t.wrongFloor+t.both)
    assert.equal(t.hit5,o.hit5+e.gained-e.lost)
    assert.equal(t.jumps,o.jumps+e.newJumps-e.fixedJumps)
    assert.equal(t.jumps,e.remainingJumps+e.newJumps)
    assert.equal(t.onTime,t.correct5s)
    assert.equal(e.gained,z.all.ticks[name+'Recovered']??0)
    assert.equal(e.restoredGain,z.recovered.ticks?.[name+'Recovered']??0)
    for(const key of ['points','absent','missed','gate','gateEarly','gateWrong','calls','early','rides','onTime'])
      assert.equal(t[key],o[key])
    assert.equal(t.wrongFloor+t.both,o.wrongFloor+o.both)
  }
}
export function merge(tag){
  const sites={},groups={},all={}
  const prior=get(tag+'-summary.json')
  for(let i=0;i<6;i++){
    const b=load(tag+i+'.json')
    assert.equal(b.synthetic,true)
    assert.equal(b.fieldVerified,false)
    assert.equal(b.fresh,tag==='fresh')
    assert.equal(b.part,i)
    assert.deepEqual(b.code,fingerprint())
    for(const [k,g] of Object.entries(b.groups)){
      const site=k.split('_')[0]
      for(const [pos,item] of Object.entries(g)){
        for(const z of [groups[k]??={},sites[site]??={},all])add(z[pos]??={},item)
      }
    }
  }
  for(const [k,g] of Object.entries(groups))
    for(const [pos,v] of Object.entries(g))validate(v,prior.groups[k][pos].extended.t)
  for(const [k,g] of Object.entries(sites))
    for(const [pos,v] of Object.entries(g))validate(v,prior.sites[k][pos].extended.t)
  for(const [pos,v] of Object.entries(all)){
    const ref=prior.all[pos]
    validate(v,ref.extended.t)
    assert.equal(v.recovered.ticks.displayed,ref.turn.t.missed-ref.extended.t.missed)
    assert.equal(v.recovered.ticks.wrongXY,ref.extended.t.wrongXY-ref.turn.t.wrongXY)
  }
  return {tag,synthetic:true,fieldVerified:false,all,sites,groups}
}
if(process.argv.includes('--merge-display')){
  for(const tag of ['base','fresh']){
    const report=merge(tag)
    save(tag+'-summary.json',report)
    for(const [pos,r] of Object.entries(report.all))
      for(const k of names)console.log(tag,pos,k,r[k].total.hit3,r[k].total.hit5,r[k].total.jumps)
  }
}
