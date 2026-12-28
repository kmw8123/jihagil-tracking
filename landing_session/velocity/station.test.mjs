import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync,existsSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {reference,stimulus,assess,accumulate,passes,audit} from './station.mjs'

const link={kind:'stairs',from:{point:[0,0,0],floor:'G'},to:{point:[6,-3,0],floor:'B1'}}
const old=reference()
const end={ms:10000,status:'mapped',transition:'stairs',floor:'B1',point:[6,-3,0]}
function score(profile='nominal',output=[end]){
  return assess(link,profile,{duration:6},{output,diag:{travelMm:6000}})
}

test('Original matrix and all source hashes are locked. Exact 40 Hz scenario and signs',()=>{
  for(const p of old.profiles){
    const {duration,events,heading}=stimulus(link,p)
    const drift=['slow','inclined'].includes(p)
    assert.equal(duration,drift?8:6)
    assert.equal(heading,p==='inclined'?Math.PI/60:0)
    assert.equal(events.length,(duration+10)*10)
    assert(events.every(v=>v.rows.length===16))
    const last=events.at(-1).rows.at(-1)
    assert.equal(last[2],'baro')
    const h=-8434.5*Math.log(last[3][0]/1e5)
    const expected={flat:0,standing:-3,opposite:3,earlyPlateau:-3,half:-1.5,fold:0,inclined:-2.8}
    assert(Math.abs(h-(expected[p]??-3))<(p==='inclined'?.08:.000001))
  }
})
test('A floor match requires one right connector. No early or opposite acceptance',()=>{
  const x=score()
  assert(x.hit&&x.three&&!x.early&&!x.wrong)
  assert(score('nominal',[{...end,ms:9999}]).early)
  assert(score('slow',[{...end,transition:'lift'}]).wrong)
  assert(score('inclined',[{...end,floor:'G'}]).wrong)
  assert(score('nominal',[end,end]).wrong)
  assert(!score('nominal',[{...end,point:[12,-3,0]}]).hit)
  const held=score('flat',[{...end,transition:null}])
  assert(!held.wrong&&held.status==='held')
  for(const p of ['flat','standing','opposite','half','fold','earlyPlateau'])assert(score(p).wrong)
})
test('Equal totals with exchanged successes still fail the paired gate',()=>{
  const before=score(),after=score('nominal',[{...end,transition:null}]),r={}
  for(const [stride,slope] of [[before,after],[after,before]])accumulate(r,{stride,slope,bothEnds:stride})
  assert.equal(r.stride.hit,r.slope.hit)
  assert.equal(r.paired.lost,1);assert.equal(r.paired.gained,1)
  assert(!passes(r.paired))
  const good={trials:10,lost:0,early:0,wrong:0}
  assert(passes(good))
  for(const k of ['lost','wrong','early'])assert(!passes({...good,[k]:1}))
})
const output=new URL('station.json',import.meta.url)
if(existsSync(output))test('Reconcile the saved 1,044 pairs with every pinned station/profile and regression',()=>{
  const result=JSON.parse(readFileSync(output,'utf8'))
  assert.equal(result.models.slope,JSON.parse(readFileSync(new URL('fit.json',import.meta.url),'utf8')).model)
  assert.equal(result.mapGatePassed,audit(result,old))
  for(const [file,digest] of Object.entries(result.source)){
    const s=readFileSync(new URL(file,import.meta.url),'utf8').replaceAll('\r\n','\n')
    assert.equal(createHash('sha256').update(s).digest('hex'),digest)
  }
  let pairs=0
  for(const [profile,row] of Object.entries(result.total)){
    const each=Object.values(result.stations).map(s=>s[profile])
    for(const arm of ['slope','stride','paired'])
      for(const [k,n] of Object.entries(row[arm]))
        if(typeof n==='number')assert.equal(n,each.reduce((v,s)=>v+(s[arm][k]??0),0))
    const changed=result.changed.filter(r=>r.profile===profile)
    assert.equal(row.paired.lost,changed.filter(c=>c.from==='hit'&&c.to!=='hit').length)
    assert.equal(row.paired.gained,changed.filter(c=>c.to==='hit'&&c.from!=='hit').length)
    assert.equal(row.paired.early,changed.filter(c=>c.early).length)
    assert.equal(row.paired.wrong,changed.filter(c=>c.wrong).length)
    pairs+=row.paired.trials
  }
  assert.equal(pairs,1044)
})
