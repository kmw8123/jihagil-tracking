// Read-only probe for the exact tick that eliminated the last active hypothesis.
// This runner has its own process. It must reproduce trace.json without changes.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync,writeFileSync} from 'node:fs'
import {Landing} from '../landing.mjs'
const at=f=>new URL(f,import.meta.url)
const read=f=>JSON.parse(readFileSync(at(f)))
const pin=f=>createHash('sha256').update(readFileSync(at(f),'utf8').replaceAll('\r\n','\n')).digest('hex')
const expected=read('trace.json')
const report={synthetic:true,fieldVerified:false,source:Object.fromEntries(
  ['departure.mjs','trace.mjs','trace.json','../landing.mjs'].map(f=>[f,pin(f)])),stations:{}}
const add=(o,k)=>o[k]=(o[k]??0)+1
const original=Landing.prototype.step
function observeLast(c,travel){
  // project() mutates c.travel and c.p even when the subsequent bound rejects it.
  // Show that the entire polyline is out of reach, even without progress
  // filtering. A closer turn would make this test inconclusive.
  if(c.travel<=travel||!c.path.length)return 'unknown'
  const end=c.link.to.point
  const {x,z}=c.path.at(-1)
  const beyond=x*(c.p[0]-end[0])+z*(c.p[2]-end[2])
  const minimum=Math.min(...c.path.map(({x,z,d,a})=>{
    const dx=c.p[0]-a[0],dz=c.p[2]-a[2]
    const projection=Math.min(d,Math.max(0,x*dx+z*dz))
    return Math.hypot(dx-x*projection,dz-z*projection)
  }))
  if(minimum>1.35)return beyond>1.35?'pastEnd':'outsidePolyline'
  if(c.travel>c.run+2.5)return 'tooLong'
  return 'other'
}
Landing.prototype.step=function(at,packet,e){
  const before=this.candidates.map(c=>({c,travel:c.travel,near:c.along>=c.run-1.2,active:!!c.active}))
  const output=original.call(this,at,packet,e)
  if(output.state==='unknown'&&before.length&&this.candidates.length===0){
    const name=this.config.key
    assert(name in expected.stations)
    const bucket=report.stations[name]??={reason:{},height:{},walking:{},phase:{},support:{},path:{}}
    const all=before.map(b=>observeLast(b.c,b.travel))
    add(bucket.reason,all.every(k=>k===all[0])?all[0]:'mixed')
    const height=before.map(({c})=>Math.abs(c.dy)-c.sign*(e.heightM-c.y))
    add(bucket.height,height.every(h=>h>.65)?'belowTargetByMoreThan65cm':
      height.every(h=>Math.abs(h)<=.65)?'within65cm':'other')
    add(bucket.walking,e.walking===true?'gait':'noGait')
    add(bucket.path,before.every(b=>b.c.path.length===1)?'straight':'polyline')
    add(bucket.phase,before.every(b=>b.near&&b.active)?'nearAndActive':'other')
    add(bucket.support,before.every(({c:{link:l}})=>l.directionKnown&&!l.simulationOnly&&l.provenance!=='inferred')?'eligible':'restricted')
  }
  return output
}
const save=process.argv.includes('--save')
if(save)process.argv.splice(process.argv.indexOf('--save'),1)
try{await import('./trace.mjs')}finally{Landing.prototype.step=original}
assert.deepEqual(Object.keys(report.stations).sort(),Object.keys(expected.stations).sort())
for(const [name,groups] of Object.entries(report.stations)){
  for(const counts of Object.values(groups))assert.equal(Object.values(counts).reduce((s,n)=>s+n,0),expected.stations[name].status.unknown)
}
console.log(JSON.stringify(report.stations))
if(save)writeFileSync(at('departure.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'})
else assert.deepEqual(report,read('departure.json'))
