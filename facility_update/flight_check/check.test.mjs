import assert from 'node:assert/strict'
import test from 'node:test'
import {readFileSync} from 'node:fs'
import {adapt,accumulate} from './measure.mjs'

const from={point:[0,0,0],floor:'G',paid:false},to={point:[2,-1,0],floor:'B1',paid:false}
const down={kind:'stairs',eligible:true,directionKnown:true,directionId:'a',id:'x',from,to}
const up={...down,directionId:'b',from:to,to:from}
const point=[1,-.5,0],output={point,paid:false,pending:false,flight:{direction:'a',progress:.5}}
const refs={spans:[{start:0,end:2,link:down}],timeline:[from,
  {floor:null,paid:false,point,t:.5,link:down,length:Math.sqrt(5)},to]}
function grade(o){
  const s={}
  accumulate(s,refs,adapt([up,down],[from,o,to]))
  return s.display
}
test('matches only the emitted directed connection and preserves the original output',()=>{
  const before=JSON.stringify(output)
  assert.equal(grade(output).joint,1)
  assert.equal(grade({...output,flight:{direction:'b',progress:.5}}).wrongDirectedFlight,1)
  assert.equal(grade({...output,flight:{direction:'a',progress:.9}}).joint,0)
  assert.equal(JSON.stringify(output),before)
})
test('missing, held, unverified and ambiguous outputs are never credited',()=>{
  for(const q of [null,{...output,pending:true},{...output,paid:true},{...output,flight:null},
    {...output,flight:{direction:'a',progress:NaN}},{...output,flight:{direction:'a',progress:1.01}}]){
    const r=grade(q)
    assert.equal(r.total,1)
    assert.equal(r.joint??0,0)
  }
  for(const links of [[down,down],[{...down,eligible:false}],[{...down,simulationOnly:true}],[up]]){
    assert.equal(adapt(links,[output])[0].flight,null)
  }
})
test('16 locked reports and every unlabelled stair frame retain the original denominator',()=>{
  const d=JSON.parse(readFileSync(new URL('result.json',import.meta.url)))
  assert.equal(d.matchedReports,16)
  assert.equal(d.strict.points,8078)
  assert.equal(d.ceiling.ceiling,7394)
  assert.equal(d.total.display.total,684)
  assert.equal(d.total.flights,36)
  assert.equal(d.total.display.total,d.total.first.total+d.total.middle.total+d.total.last.total)
  assert.equal(d.strict.hit5+d.strict.wrongXY+d.strict.wrongFloor+d.strict.both+d.strict.missed+d.strict.absent,8078)
  for(const s of [d.total,...Object.values(d.byMap)]){
    assert.equal(s.entry.total,s.flights)
    assert.equal(s.exit.total,s.flights)
    assert.equal(s.display.total,['missing','noFlight','wrongDirectedFlight','fareMismatch','matched'].reduce((a,k)=>a+(s.display[k]??0),0))
    assert.ok((s.display.joint??0)<=(s.display.matched??0))
    assert.ok(!('leading' in s))
  }
})
