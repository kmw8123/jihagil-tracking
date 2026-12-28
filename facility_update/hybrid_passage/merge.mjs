import assert from 'node:assert/strict'
import {load,save} from '../gate_timing/audit.mjs'
import {combine} from '../joint_passage/run.mjs'
import {dir,stamp,check} from './run.mjs'
const names=['horizontal','barometer','joint','corrected']
export function merge(){
  const code=stamp(),groups={},sites={},directions={},all={}
  let meta
  for(let i=0;i<4;i++){
    const p=load(dir+'part'+i+'.json')
    assert.ok(p.i===i&&p.synthetic&&!p.fieldVerified)
    assert.deepEqual(p.code,code)
    meta??=p.meta
    assert.deepEqual(p.meta,meta)
    for(const [key,r] of Object.entries(p.groups)){
      const {correction,perturbed,paired}=r
      const g={correction,perturbed,paired}
      for(const name of names){
        const {devices,...arm}=r[name]
        g[name]=arm
        for(const [k,v] of Object.entries(devices)){
          const q=directions[key+'/'+k]??={way:v.way}
          assert.equal(q.way,v.way)
          combine(q[name]??={},v.total)
        }
      }
      for(const holder of [groups[key]??={},sites[key.split('_')[0]]??={},all])combine(holder,g)
    }
  }
  assert.equal(Object.keys(directions).length,46)
  for(const v of [all,...Object.values(groups),...Object.values(sites)])check(v)
  const original=load('../joint_passage/base.json')
  for(const name of names){
    const t=all[name].t
    assert.equal(t.runs,281)
    assert.equal(t.points,171076)
    assert.equal(t.absent,8353)
    assert.equal(t.rides,645)
    for(const [k,d] of Object.entries(directions)){
      const known=original.directions.centre[k]
      assert.equal(known.way,d.way)
      assert.equal(known.joint.rides,d[name].rides)
    }
    assert.equal(t.onTime,Object.values(directions).reduce((a,b)=>a+b[name].onTime,0))
  }
  return {synthetic:true,fieldVerified:false,code,meta,groups,sites,directions,all}
}
if(process.argv.includes('--hybrid-report')){
  const r=merge()
  save(dir+'summary.json',r)
  for(const key of names)console.log(key,r.all[key].t)
}
