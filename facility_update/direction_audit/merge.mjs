import assert from 'node:assert/strict'
import {writeFileSync,existsSync} from 'node:fs'
import {pins,read,sum} from './run.mjs'
function collect(o,u){
  for(const k of ['routes','changed','held','blocks'])o[k]=(o[k]??0)+u[k]
  for(const kind of ['centre','side']){
    const z=o[kind]??={diff:{}},a=u[kind]
    sum(z.diff,a.diff)
    for(const arm of ['before','after']){
      const f=z[arm]??={total:{},devices:{}}
      sum(f.total,a[arm].total)
      for(const [id,s] of Object.entries(a[arm].devices)){
        const d=f.devices[id]??={first:s.first,way:s.way,total:{}}
        assert.equal(d.first,s.first)
        assert.equal(d.way,s.way)
        sum(d.total,s.total)
      }
    }
  }
}

export function review(batches,registry){
  const raw={},groups={},strata={},all={centre:{},side:{}}
  const out=(d,k)=>d[k]??={total:{},directions:0,macro:0,none:0,every:0}
  assert.equal(batches.length,6)
  for(const [i,b] of batches.entries()){
    assert.equal(b.part,i)
    assert.equal(b.synthetic,true)
    assert.equal(b.fieldVerified,false)
    assert.deepEqual(b.source,pins())
    for(const [k,o] of Object.entries(b.groups))collect(raw[k]??={},o)
  }
  for(const [key,r] of Object.entries(raw)){
    const ref=registry.reports[key]
    assert.equal(r.routes,ref.all.routes)
    const z=groups[key]={routes:r.routes,changed:r.changed,held:r.held,blocks:r.blocks}
    for(const kind of ['centre','side']){
      const c=r[kind],e=z[kind]={diff:c.diff},pool=all[kind]
      assert.equal(c.diff.better+c.diff.worse+c.diff.tie,r.routes)
      assert.equal(c.before.total.hit5+c.diff.gained-c.diff.lost,c.after.total.hit5)
      sum(pool.diff??={},c.diff)
      for(const arm of ['before','after']){
        const {total,devices}=c[arm]
        assert.equal(total.runs,r.routes)
        assert.equal(total.points,total.hit5+total.wrongFloor+total.wrongXY+total.both+total.missed+total.absent)
        assert.equal(total.rides,ref.all.passages)
        assert.equal(total.rides,total.vertical)
        assert.equal(total.onTime,total.correct5s)
        assert.equal(total.open,total.dropped-total.recovered)
        assert.equal(Object.keys(devices).length,ref.all.directions)
        assert.equal(Object.values(devices).filter(x=>x.first>=16).length,
          ref.all.directions-ref.initial.directions-registry.checks[key].newHere)
        const check={}
        e[arm]=total
        for(const dev of Object.values(devices)){
          const group=dev.first>=16?'extra':'earlier'
          const t=dev.total
          sum(check,t)
          for(const dest of [out(pool,arm),out(strata,[group,kind,arm].join('_')),
            out(strata,[key,dev.way,kind,arm].join('_'))]){
            ++dest.directions
            dest.macro+=t.onTime/t.rides
            dest.none+=+(t.onTime===0)
            dest.every+=+(t.onTime===t.rides)
            if(dest!==pool[arm])sum(dest.total,t)
          }
        }
        sum(pool[arm].total,total)
        for(const [k,n] of Object.entries(check))assert.equal(total[k],n)
      }
    }
  }
  for(const q of [...Object.values(strata),...Object.values(all).flatMap(s=>[s.before,s.after])]){
    q.macro=Number((q.macro/q.directions*100).toFixed(3))
    assert.ok(q.none+q.every<=q.directions)
  }
  for(const p of Object.values(all)){
    assert.equal(p.before.directions,46)
    assert.equal(p.before.total.rides,645)
    assert.equal(p.before.total.runs,281)
    assert.equal(p.before.total.points,p.after.total.points)
  }
  return {synthetic:true,fieldVerified:false,all,strata,groups}
}
if(process.argv.includes('--summarize-directions')){
  const d=review(Array.from({length:6},(_,i)=>read('batch'+i+'.json')),read('../parallel_motion/inventory.json'))
  const p=new URL('summary.json',import.meta.url)
  if(existsSync(p))assert.deepEqual(read('summary.json'),d)
  else writeFileSync(p,JSON.stringify(d,null,2)+'\n',{flag:'wx'})
}
