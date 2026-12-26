// These are synthetic motion and score scenarios. No labels or route objects enter either detector.
import {resolve,join} from 'node:path'
import {readFileSync,existsSync,writeFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import {hash,json} from '../station_system/source.mjs'
import {StairAgreement} from './agreement.mjs'

const base=resolve(process.argv[2],'artifacts/line1/dec26')
const folder=join(base,'stair-motion'),trial=join(base,'pc-platform-curve')
const get=(dir,name)=>import(pathToFileURL(join(dir,name)))
const {prepare}=await get(folder,'live.mjs')
const {ProjectedStairs}=await get(folder,'xy.mjs')
const {StationSurface}=await get(trial,'final.ts')
const fixture=json(join(folder,'fixture.json'))
const manifest=json(join(trial,'manifest.json'))
const station='st-1725'
const files=manifest.extra[station]
assert(fixture.synthetic&&fixture.cases.length===4)
const [doc,binary]=['walk.json','surface.bin'].map((k,j)=>{
  const raw=readFileSync(resolve(trial,files.path,k))
  assert.equal(hash(raw),fixture.digests[j])
  assert.equal(hash(raw),files.files[k])
  return raw
})
const data=JSON.parse(doc)
const map=new StationSurface(data,binary.buffer.slice(binary.byteOffset,binary.byteOffset+binary.byteLength))
Object.defineProperty(data,'routes',{get(){throw Error('Destination input disallowed')}})
const context=prepare(map)
const scenarios={
  up:[[.1,.8,.1],[.1,.8,.1]],down:[[.1,.1,.8],[.1,.1,.8]],
  half:[[.1,.8,.1],[.8,.1,.1]],reversed:[[.1,.8,.1],[.1,.1,.8]],
  idle:[[.9,.05,.05],[.9,.05,.05]],none:[null,null]
}
const stats={}
for(const span of [1,5]) {
  const row={trials:0,appropriate:0,hints:0,wrong:0,flatOrTurn:0,opposite:0,missing:0}
  for(const f of fixture.cases)for(const [caseName,scores] of Object.entries(scenarios)){
    assert.equal(f.station,station)
    assert.equal(f.dtMs,100)
    const projector=new ProjectedStairs(context,f.startCell,0)
    const decision=new StairAgreement(station,projector)
    const result=[]
    for(let k=0;k<f.moves.length;k+=span){
      const [dx,dz]=f.moves.slice(k,k+span).reduce(([x,z],[i,j])=>[x+i,z+j],[0,0])
      const ms=(k+span)*100
      const probs=ms===1500?scores[0]:ms===2000?scores[1]:null
      const r=decision.push({station,ms,dx,dz,scores:probs,observedMs:probs?ms:null})
      if(r.status==='hint')result.push(r.direction)
    }
    const correct=f.expected.kind==='entry'&&caseName===f.expected.direction
    row.trials++
    row.appropriate+=Number(correct)
    row.hints+=result.length
    if(f.expected.kind!=='entry')row.flatOrTurn+=result.length
    if(!correct&&['up','down'].includes(caseName))row.opposite+=result.length
    if(correct&&!result.length)row.missing++
    if(!correct||result.length>1||result[0]!==caseName)row.wrong+=result.length
  }
  assert.equal(row.wrong,0)
  stats[span===1?'tenHz':'twoHz']=row
}
const stamp=p=>hash(readFileSync(p))
const report={synthetic:true,realStationTracks:0,stats,
  geometry:fixture.digests,fixture:stamp(join(folder,'fixture.json')),engine:stamp(join(trial,'final.ts')),
  direction:stamp(join(folder,'live.mjs')),projection:stamp(join(folder,'xy.mjs')),
  script:stamp(import.meta.filename),agreement:stamp(join(import.meta.dirname,'agreement.mjs'))}
const path=join(import.meta.dirname,'fixture.json')
if(existsSync(path))assert.deepEqual(report,json(path))
else writeFileSync(path,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
console.log(stats)
