import assert from 'node:assert/strict'
import test from 'node:test'
import {readFileSync,existsSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {status} from './run.mjs'

test('pre-gap status never reads the future or treats an absent display as tracked',()=>{
  const p={paid:true,floor:1,point:[0,0,0]}
  const t=[p,null,null,p]
  const a=[p,{pending:true},{pending:true}]
  assert.equal(status(t,a,3,0),'lost')
  assert.equal(status(t,a,3,1),'tracked')
  assert.equal(status(t,[{pending:true},...a.slice(1)],3,2),'uncertain')
  assert.equal(status(t,[{...p,paid:false}],3,1),'uncertain')
  assert.equal(status(t,[{...p,floor:2}],3,1),'uncertain')
  assert.equal(status(t,[{...p,point:[5.001,0,0]}],3,1),'uncertain')
})
for(const n of [4,1]){
  const file=new URL('result'+n+'.json',import.meta.url)
  if(n===1&&!existsSync(file))continue
  test('all available lift arrivals and failure denominators preserved, gap '+n,()=>{
    const d=JSON.parse(readFileSync(file))
    assert.equal(d.n,n)
    assert.equal(d.synthetic,true)
    assert.equal(d.fieldVerified,false)
    for(const [k,v] of Object.entries(d.source))
      assert.equal(createHash('sha256').update(readFileSync(new URL(k,import.meta.url))).digest('hex'),v)
    const sum=k=>Object.values(d.stations).reduce((a,b)=>a+b[k],0)
    assert.equal(d.prefixes,6*sum('routes'))
    for(const s of Object.values(d.stations)){
      assert.equal(s.routes,Math.max(0,Math.min(8,s.unique-8)))
      assert.equal(s.attempts,s.walks+Object.values(s.held).reduce((a,b)=>a+b,0))
    }
    for(const name of ['center','left','right']){
      const t=d.tables[name]
      assert.equal(t.all.runs,sum('lifts'))
      assert.equal(t.first.runs,sum('routes'))
      for(const key of Object.keys(t.all)){
        for(const group of [['tracked','uncertain','lost'],['first','later'],['ddp','wangsimni']]){
          assert.equal(group.reduce((a,b)=>a+(t[b]?.[key]??0),0),t.all[key])
        }
      }
      for(const r of Object.values(t)){
        for(const k of ['gap','exit']){
          assert.equal(r[k+'_gapHit']+r[k+'_gapClaim'],0)
          assert.ok(r[k+'_target5']<=r.runs&&r[k+'_afterHit']<=r[k+'_afterTicks'])
        }
        assert.equal(r.exit_target5-r.gap_target5,r.gain-r.loss)
      }
      if(t.lost)assert.equal(t.lost.exit_target5+t.lost.gap_target5,0)
      if(name!=='center'){
        const p=d.pairs[name]
        assert.equal(p.all.events,sum('lifts'))
        assert.equal((p.changed?.events??0)+sum(name+'UnchangedLifts'),sum('lifts'))
        assert.equal(p.all.side-p.all.center,p.all.gain-p.all.loss)
      }
    }
  })
}
test('both gap durations use identical counts and pre-gap strata, no raw arrays',()=>{
  function inspect(x){
    if(typeof x==='object'&&x!==null){
      assert.equal(Array.isArray(x),false)
      for(const v of Object.values(x))inspect(v)
    }
  }
  const [d,f]=[1,4].map(n=>JSON.parse(readFileSync(new URL('result'+n+'.json',import.meta.url))))
  for(const a of [d,f])inspect(a)
  assert.deepEqual(d.source,f.source)
  assert.deepEqual(d.stations,f.stations)
  for(const dir of ['center','left','right'])for(const k of Object.keys(f.tables[dir])){
    const x=d.tables[dir][k],y=f.tables[dir][k]
    for(const tag of ['clean5','active','runs','gap_ticks','gap_unlabeled'])assert.equal(x[tag],y[tag])
    assert.equal(x.exit_afterTicks-y.exit_afterTicks,3*x.runs)
  }
})
