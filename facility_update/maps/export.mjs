// stdout is for a local pipe, not a file to commit. No input GPS or itinerary.
import {parseArgs} from 'node:util'
import {resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import {mobile,mobileIds} from './mobile.mjs'
const {values:v}=parseArgs({options:{
  app:{type:'string'},station:{type:'string'},mobile:{type:'boolean'},all:{type:'boolean'},summary:{type:'boolean'}
}})
assert.equal([v.station,v.mobile,v.all].filter(Boolean).length,1,'Specify --station st-0222, --mobile, or --all')
if(v.station)assert(/^st-\d+$/.test(v.station),'Station ID expected')
const root=resolve(v.app??fileURLToPath(new URL('../../../station-guide/',import.meta.url)))
const selected=rows=>v.station?rows.filter(r=>r.station===v.station):rows
const result=[]
if(v.mobile||v.all||Object.values(mobileIds).includes(v.station))result.push(...selected(await mobile(root)))
if(v.all||v.station&&!result.length){
  const {extended}=await import('./pc.mjs')
  for await(const row of extended(root,v.station))result.push(row)
}
assert.equal(result.length,v.all?105:v.mobile?3:1,'Unknown station or changed menu')
assert.equal(new Set(result.map(x=>x.station)).size,result.length)
const count=links=>Object.fromEntries(['gate','stairs','escalator','elevator'].map(k=>{
  const items=links.filter(l=>l.kind===k)
  return [k,{records:items.length,directions:items.filter(l=>l.directionKnown).length,
    eligible:items.filter(l=>l.eligible).length}]
}))
const data=v.summary?result.map(s=>({station:s.station,...count(s.links),excluded:s.excluded.length})):result
process.stdout.write(JSON.stringify(v.station?data[0]:data)+'\n')
