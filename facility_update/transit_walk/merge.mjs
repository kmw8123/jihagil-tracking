import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {verify} from './run.mjs'
export const load=p=>JSON.parse(readFileSync(new URL(p,import.meta.url)))
export function combine(x,y){
  if(x===undefined)return y
  if(y===undefined)return x
  if(typeof x==='number'){
    assert.ok(Number.isSafeInteger(x)&&Number.isSafeInteger(y)&&x>=0&&y>=0)
    return x+y
  }
  if(typeof x==='object'){
    assert.ok(x&&y&&!Array.isArray(x)&&!Array.isArray(y))
    return Object.fromEntries([...new Set([...Object.keys(x),...Object.keys(y)])].map(k=>[k,combine(x[k],y[k])]))
  }
  assert.equal(x,y)
  return x
}
export function reference(r){
  const archive=load('../../stepfree_audit/rows.json')
  const blocked=load('../../blocked_motion/audit.json').stations.flatMap(s=>s.origins)
  const group=r.historical
  const fixed=archive.filter(q=>q.reason==='fixed'),historical={
    total:archive.length,elevator:archive.filter(t=>t.mode==='승강기 우선').length,
    fixed:fixed.length,remaining:archive.length-fixed.length,
    associatedMenus:fixed.reduce((a,x)=>a+(x.routes??[x.route]).length,0)
  }
  assert.equal(historical.fixed,r.fixed)
  assert.equal(historical.associatedMenus,group.fixedMenus.total)
  assert.equal(historical.elevator,449)
  const history={
    attempts:blocked.reduce((a,z)=>a+z.attempts.length,0),starts:blocked.length,
    menus:blocked.reduce((a,z)=>a+z.checks.menus,0),
    matchedAttempts:r.blockedTries,matchedStarts:r.blockedStarts,
    matchedMenus:group.blockedNormal.total+group.blockedElevator.total
  }
  assert.ok(history.matchedStarts<=history.starts&&history.matchedAttempts<=history.attempts&&history.matchedMenus<=history.menus)
  return {historical,history}
}
export function check(r){
  verify(r)
  assert.equal(r.simulated,true)
  assert.equal(r.fieldVerified,false)
  assert.equal(r.authorization,false)
  assert.equal(r.normal.hasStairs>=0,true)
  assert.equal((r.normal.noFlight??0)+(r.normal.beforeOnly??0)+(r.normal.afterOnly??0)+(r.normal.bothSides??0),r.normal.enhanced)
  assert.equal((r.normal.otherPath??0)+(r.normal.unchangedPath??0),r.normal.enhanced)
  assert.equal(r.normal.gain,r.all.gain)
  assert.equal(r.elevator.gain,0)
  for(const k of ['origin','service','sources']){
    for(const key of ['total','arrived','closed','enhanced','gain']){
      assert.equal(Object.values(r[k]).reduce((a,x)=>a+x[key],0),r.all[key])
    }
  }
  return true
}
if(process.argv.includes('--merge')){
  const a=load('part0.json'),b=load('part1.json')
  assert.equal(a.stations,51)
  assert.equal(b.stations,51)
  const result=combine(a,b)
  console.log(JSON.stringify(result))
  check(result)
  const p=new URL('summary.json',import.meta.url)
  const output=JSON.stringify(result,null,2)+'\n'
  assert.ok(Buffer.byteLength(output)<500000)
  if(existsSync(p))assert.deepEqual(load('summary.json'),result)
  else writeFileSync(p,output,{flag:'wx'})
  console.log(JSON.stringify(reference(result)))
}
