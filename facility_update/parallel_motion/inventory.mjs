import {visitCore} from '../core_surface/dataset.mjs'
import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const bins=['initial','paired','additional','combined','other','all']
function counter(){return {routes:0,passages:0,start:new Set(),end:new Set(),gates:new Set(),approaches:new Set(),devices:new Set(),directions:new Set(),up:new Set(),down:new Set()}}
function collect(c,row){
  const {truth,origin,events,observations}=row
  c.routes++
  c.start.add(JSON.stringify(origin))
  c.end.add(JSON.stringify(truth.at(-1)))
  for(const e of events){
    if(e.kind==='gate'){
      c.gates.add(e.bankIndex)
      c.approaches.add(JSON.stringify([origin,observations.slice(0,e.sample)]))
    }else{
      c.passages++
      c.devices.add(e.link.id)
      c.directions.add(e.link.directionId)
      c[e.link.to.point[1]>e.link.from.point[1]?'up':'down'].add(e.link.directionId)
    }
  }
}
function publicView(c){return Object.fromEntries(Object.entries(c).map(([k,v])=>[k,v instanceof Set?v.size:v]))}
export async function inventory(){
  const seen={},total={},counts={},checks={}
  const summary=await visitCore(row=>{
    const site=row.map.key,k=site+'_'+row.mode
    const all=seen[k]??=new Set()
    const hash=JSON.stringify([row.origin,row.observations])
    if(all.has(hash))return
    const n=all.size
    all.add(hash)
    const tags=[n<8?'initial':n<12?'paired':n<16?'additional':'other','all']
    if(n>=8&&n<16)tags.push('combined')
    for(const name of tags){
      collect((counts[k]??={})[name]??=counter(),row)
      collect((total[site]??={})[name]??=counter(),row)
    }
  },{limit:Infinity,allow:k=>k!=='gangnam'})
  const reports={}
  for(const [k,groups] of Object.entries({...counts,...total})){
    for(const name of bins){
      const v=publicView(groups[name]??counter())
      assert.equal(v.up+v.down,v.directions)
      ;(reports[k]??={})[name]=v
    }
    const full=groups.all,old=groups.initial,used=groups.combined
    const measure=(a,b)=>[...a].filter(x=>!b.has(x)).length
    checks[k]={outside:measure(full.directions,used.directions),newHere:measure(used.directions,old.directions),
      overlap:used.directions.size-measure(used.directions,old.directions),
      unseenEntries:measure(used.start,old.start),unseenGates:measure(used.gates,old.gates)}
  }
  return {synthetic:true,fieldVerified:false,summary,reports,checks}
}
if(process.argv.includes('--inventory')){
  const report=await inventory()
  writeFileSync(new URL('inventory.json',import.meta.url),JSON.stringify(report,null,2)+'\n',{flag:'wx'})
}
