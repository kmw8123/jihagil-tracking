import assert from 'node:assert/strict'
import {pathToFileURL} from 'node:url'
import {readFileSync,writeFileSync} from 'node:fs'
import {root} from '../surface_set/run.mjs'
import {visitCore} from '../core_surface/dataset.mjs'
import {animation} from '../turn_reference/reference.mjs'
import {fullMap} from '../corridor_graph/map.mjs'
import {perturb,prior} from '../floor_bank/experiment.mjs'
import {stream} from '../corridor_graph/model.mjs'
import {withStairs} from '../approach_graph/measure.mjs'
import {distance,dot,norm,vector} from '../surface.mjs'
import {reader,step} from '../arrival_delay/display.mjs'
import {gradePass} from '../arrival_delay/measure.mjs'
import {grade} from '../terrain/measure.mjs'
import {prepare,retime,speeds} from './time.mjs'

const add=(s,k,v=1)=>s[k]=(s[k]??0)+v
export const profiles=['original','mean','mode']
export const methods=['raw','turn']
export function replay(graph,origin,observations){
  const filter=reader({graph,origin})
  const path={raw:[],turn:[]}
  for(const {ms,delta,pressure} of observations){
    const r=step(filter,{ms,delta,pressure})
    for(const k of methods){
      assert.equal(r[k].ms,ms)
      path[k].push(r[k])
    }
  }
  return path
}
function paired(out,data,paths,span){
  const {end,link}=span
  const axis=vector(link.from.point,link.to.point)
  const next=data.observations[end+1].delta
  const sideways=norm(next)>=.30&&Math.abs(dot(axis,next))<norm(axis)*norm(next)*Math.cos(3*prior.angle_rad)
  add(out,'count')
  add(out,'cleanLateral',+sideways)
  for(const j of [0,1,2,4,10]){
    const t=end+j,s=out['s'+j/2]??={},r=data.truth[t]
    const hit=p=>!!(r&&p&&!p.pending&&r.floor===link.to.floor&&p.floor===r.floor&&
      p.point?.every(Number.isFinite)&&distance(r.point,p.point)<=5)
    const a=hit(paths.raw[t]),b=hit(paths.turn[t])
    add(s,'gained',+(!a&&b))
    add(s,'lost',+(a&&!b))
    add(s,'both',+(a&&b))
    add(s,'neither',+(!a&&!b))
  }
}
function score(report,data,paths,key,seedIndex){
  const pairs=report.pairs??={}
  for(const span of data.spans)paired(pairs[key+'_'+span.dir]??={},data,paths,span)
  for(const k of methods){
    const p=paths[k],g=grade(data,p),s=report[k]??={}
    add(s,'walks')
    add(s,'total',p.length)
    for(const name of ['noCabinReference','hit3','hit5','missed','wrongXY','wrongFloor','both','gate','gateWrong','gateEarly','end5']){
      assert.ok(Number.isFinite(g[name]))
      add(s,name,g[name])
    }
    for(const span of data.spans){
      for(const name of ['all',span.dir,key+'_'+span.dir,'noise'+seedIndex]){
        const a=s[name]??={}
        gradePass(a,p,data.truth,span)
        add(a,'ticks',span.end-span.start)
        add(a,'lagMs',Math.round(span.lag*1000))
      }
    }
  }
}
export function validate(r){
  for(const profile of profiles){
    const result=r[profile]
    for(const [name,x] of Object.entries(result.pairs)){
      for(const [d,v] of Object.entries(x).filter(([d])=>d.startsWith('s'))){
        assert.equal(v.gained+v.lost+v.both+v.neither,x.count)
        assert.equal(v.gained+v.both,result.turn[name].delay[d].same5??0)
        assert.equal(v.lost+v.both,result.raw[name].delay[d].same5??0)
      }
    }
    for(const k of methods){
      const s=result[k]
      assert.equal(s.walks,16)
      assert.equal(s.all.count,32)
      assert.equal(s.up.count,8)
      assert.equal(s.down.count,24)
      assert.equal(s.total,s.hit5+s.missed+s.noCabinReference+s.wrongFloor+s.wrongXY+s.both)
      assert.equal(s.total-s.noCabinReference,r.original.raw.total-r.original.raw.noCabinReference)
      assert.equal(s.noCabinReference,s.all.ticks-s.all.count)
      for(const a of [s.all,s.up,s.down,s.noise0,s.noise1,s.ddp_down,s.wangsimni_up,s.wangsimni_down]){
        for(const d of Object.values(a.delay)){
          assert.equal(d.total,a.count)
          assert.equal(d.total,['missing','wrongFloor','same5','far','absent'].reduce((n,x)=>n+(d[x]??0),0))
        }
      }
    }
  }
}
export async function run(){
  const sites=await animation(root)
  const seen=new Map(),physical=new Map()
  const r={synthetic:true,fieldVerified:false,seq:[8,9,10,11],speeds,paths:0,frames:0}
  await visitCore(row=>{
    const key=row.map.key,h=seen.get(key)??new Set(),hash=JSON.stringify([row.origin,row.observations])
    if(h.has(hash))return
    const seq=h.size
    h.add(hash);seen.set(key,h)
    if(seq<8||seq>11)return
    const sections=prepare(row,sites[key])
    for(const s of sections){
      const name=key+'_'+(s.link.to.point[1]>s.link.from.point[1]?'up':'down')
      const bank=physical.get(name)??new Set()
      bank.add(s.link.directionId)
      physical.set(name,bank)
    }
    r.paths++
    r.frames+=row.counts.frames
    for(const profile of profiles){
      const data=retime(row,sections,profile)
      for(let j=0;j<2;j++){
        const seed=830001+(key==='ddp'?0:100)+seq*2+j
        const obs=perturb(data.observations,seed)
        const paths=replay(row.graph,row.origin,obs)
        if(process.argv.includes('--check')){
          const expected=stream({graph:row.graph,origin:row.origin,prior},obs,withStairs)
          assert.deepEqual(paths.raw,expected.path)
        }
        score(r[profile]??={},data,paths,key,j)
      }
    }
    console.error('checked',key,seq)
  },{limit:12,compileStation:fullMap,allow:(k,m)=>k!=='gangnam'&&m==='stairs'})
  assert.equal(r.paths,8)
  r.uniqueDirectedStairs=Object.fromEntries(Array.from(physical,([name,ids])=>[name,ids.size]))
  validate(r)
  return r
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  const data=await run(),file=new URL('summary.json',import.meta.url)
  if(process.argv.includes('--check'))assert.deepEqual(data,JSON.parse(readFileSync(file)))
  else writeFileSync(file,JSON.stringify(data,null,2)+'\n')
  for(const p of profiles)for(const k of methods){
    const s=data[p][k]
    console.log(p,k,s.total,s.noCabinReference,s.hit5,s.missed,s.gate,s.end5)
    for(const x of ['all','up','down']){
      const t=s[x]
      console.log(x,t.count,t.prematureCue,t.prematureFloor,t.relapse,
        ...Object.values(t.delay).map(d=>[d.same5??0,d.missing??0,d.wrongFloor??0,d.cueByTime].join('/')))
    }
  }
}
