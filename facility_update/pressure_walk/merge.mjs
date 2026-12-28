import assert from 'node:assert/strict'
import {combine} from '../joint_passage/run.mjs'
import {load,save} from '../gate_timing/audit.mjs'
import {dir,stamp,check} from './run.mjs'
const models=['raw','slow','fast']
export function merge(){
  const code=stamp(),results={}
  let meta
  for(let i=0;i<6;i++){
    const p=load(dir+'part'+i+'.json')
    assert.ok(p.i===i&&p.synthetic&&!p.fieldVerified)
    assert.deepEqual(code,p.code)
    meta??=p.meta
    assert.deepEqual(meta,p.meta)
    for(const kind of ['clean','noisy']){
      const body=results[kind]??={groups:{},sites:{},all:{},directions:{}}
      for(const [key,q] of Object.entries(p.groups[kind])){
        const v={stats:q.stats}
        for(const name of models){
          const {devices,...record}=q[name]
          v[name]=record
          for(const [slot,x] of Object.entries(devices)){
            const dest=body.directions[key+'/'+slot]??={way:x.way}
            assert.equal(dest.way,x.way)
            combine(dest[name]??={},x.total)
          }
        }
        for(const dest of [body.all,body.sites[key.split('_')[0]]??={},body.groups[key]??={}])combine(dest,v)
      }
    }
  }
  const r=load('../joint_passage/base.json').directions.centre
  for(const body of Object.values(results)){
    assert.equal(Object.keys(body.directions).length,46)
    for(const x of [body.all,...Object.values(body.groups),...Object.values(body.sites)])check(x)
    for(const k of models){
      const t=body.all[k].t
      assert.equal(t.runs,281)
      assert.equal(t.points,171076)
      assert.equal(t.absent,8353)
      assert.equal(t.rides,645)
      assert.equal(t.onTime,Object.values(body.directions).reduce((a,v)=>a+v[k].onTime,0))
      for(const [id,q] of Object.entries(body.directions)){
        assert.equal(q.way,r[id].way)
        assert.equal(q[k].rides,r[id].joint.rides)
      }
    }
  }
  assert.deepEqual(results.clean.all.stats,results.noisy.all.stats)
  return {code,meta,results,synthetic:true,fieldVerified:false}
}
if(process.argv.includes('--continuous-report')){
  const r=merge()
  save(dir+'summary.json',r)
  for(const [kind,b] of Object.entries(r.results)){
    console.log(kind,b.all.stats)
    for(const k of models)console.log(k,b.all[k].t)
  }
}
