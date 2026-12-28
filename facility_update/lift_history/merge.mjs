import assert from 'node:assert/strict'
import {existsSync,writeFileSync} from 'node:fs'
import {sum,read} from '../direction_audit/run.mjs'
import {get,stamps} from './run.mjs'
export function merge(prefix){
  const groups={},all={},macro={},sites={}
  const pinned=read('summary.json')
  for(let i=0;i<6;i++){
    const b=get(prefix+i+'.json')
    assert.equal(b.part,i)
    assert.equal(b.fresh,prefix==='fresh')
    assert.equal(b.synthetic,true)
    assert.equal(b.fieldVerified,false)
    assert.deepEqual(b.code,stamps())
    for(const [k,series] of Object.entries(b.groups))for(const [pos,alg] of Object.entries(series)){
      for(const [name,row] of Object.entries(alg)){
        for(const g of [groups[k]??={},sites[k.split('_')[0]]??={},all]){
          const r=(g[pos]??={})[name]??={t:{},audit:{}}
          sum(r.t,row.total)
          sum(r.audit,row.checks)
        }
        for(const [slot,dev] of Object.entries(row.devices)){
          const key=[k,slot].join('/')
          const part=(macro[pos]??={})[key]??={way:dev.way}
          assert.equal(part.way,dev.way)
          sum(part[name]??={},{rides:dev.total.rides,correct:dev.total.onTime})
        }
      }
    }
  }
  for(const pos of ['centre','side']){
    const v=all[pos],list=Object.values(macro[pos])
    assert.equal(list.length,46)
    if(prefix==='base')assert.deepEqual(v.turn.t,pinned.all[pos].after.total)
    for(const [name,z] of Object.entries(v)){
      const t=z.t,a=z.audit
      assert.equal(t.rides,645)
      assert.equal(t.runs,281)
      assert.equal(t.points,v.turn.t.points)
      assert.equal(t.points,t.hit5+t.missed+t.absent+t.wrongXY+t.wrongFloor+t.both)
      assert.equal(t.hit5-v.turn.t.hit5,a.gained-a.lost)
      assert.equal(t.onTime,list.reduce((n,r)=>n+r[name].correct,0))
      assert.equal(a.attempts,a.correct+a.overdue+a.wrong)
      assert.equal(a.lost,0)
      assert.ok(a.terminal<=t.dead)
      z.macro=Number((100*list.reduce((n,r)=>n+r[name].correct/r[name].rides,0)/list.length).toFixed(3))
      z.up=list.filter(r=>r[name].correct>r.turn.correct).length
      z.down=list.filter(r=>r[name].correct<r.turn.correct).length
    }
  }
  return {synthetic:true,fieldVerified:false,prefix,all,sites,groups,macro}
}
if(process.argv.includes('--merge-history')){
  for(const prefix of ['base','fresh']){
    const result=merge(prefix)
    const file=prefix+'-summary.json',url=new URL(file,import.meta.url)
    if(existsSync(url))assert.deepEqual(result,get(file))
    else writeFileSync(url,JSON.stringify(result,null,2)+'\n',{flag:'wx'})
    for(const [pos,v] of Object.entries(result.all))for(const [name,r] of Object.entries(v))
      console.log(prefix,pos,name,r.t.hit5,r.t.all,r.t.onTime,r.audit.attempts,r.audit.terminal)
  }
}
