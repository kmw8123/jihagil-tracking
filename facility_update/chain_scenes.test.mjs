import test from 'node:test'
import assert from 'node:assert/strict'
import {chains} from './chain_scenes.mjs'
import {signal} from './scenes.mjs'
import {distance,vector} from './surface.mjs'

const end=(x,z,paid,floor='B1',y=0,axis=[1,0])=>({point:[x,y,z],paid,floor,axis})
function gate(id,x,paid){
  return {id,kind:'gate',physicalId:id,bankId:id,eligible:true,center:[x,0,0],
    from:end(x-1,0,paid),to:end(x+1,0,!paid),direction:'forward'}
}
const rev=e=>({...e,axis:[-1,0]})
const first=gate('entry',0,false)
const back={...first,from:rev(first.to),to:rev(first.from),direction:'reverse'}
const exit=gate('exit',10,true)
const stair={id:'stair',physicalId:'stair',kind:'stairs',eligible:true,
  from:end(7,4,true),to:end(11,4,true,'B2',-3)}
const sample={links:[first,back,stair]}
function engine({instrument=true,wall,barrier=false,wrongBank=false}={}){
  return (a,path)=>{
    const hits=[],points=[]
    let p=a.point,paid=a.paid
    for(const [index,q] of path.entries()){
      if(a.floor==='B1'){
        const n=Math.max(1,Math.ceil(distance(p,q)/.05))
        for(let j=1;j<=n;j++){
          const [x,,z]=q.map((v,k)=>p[k]+(v-p[k])*j/n)
          if(wall?.(x,z))return null
          const state=x>=0&&x<10&&!(barrier&&x>=4&&x<5)
          if(paid!==state){
            hits.push({index,bankId:wrongBank?null:x<1?'entry':x>=9?'exit':'unexpected'})
            paid=state
          }
        }
      }
      points.push(q.slice())
      p=q
    }
    return {point:p,points,paid,crossings:hits.length,...instrument&&{hits}}
  }
}
function validate(s){
  const {truth,links,crossed,settled}=s
  assert.equal(links.length,2)
  assert(links.every(l=>l.eligible))
  assert.equal(links[0].kind,'gate')
  assert.equal(links[0].to.floor,links[1].from.floor)
  assert.equal(links[0].to.paid,links[1].from.paid)
  assert(crossed[0]>=7&&crossed[1]>crossed[0]&&crossed[1]<truth.length-8)
  assert.deepEqual(settled,crossed)
  assert.deepEqual(truth[0].point,s.origin.point)
  const signals=signal(s,'clean')
  for(let i=1;i<truth.length;i++){
    assert.equal(signals[i].ms,500*i)
    assert(distance(truth[i].point,truth[i-1].point)<.70)
    assert.deepEqual(truth[i].step,vector(truth[i-1].point,truth[i].point))
  }
}
test('Two labels, same-bank return, deterministic input order, 500 ms cadence',()=>{
  const data=chains(sample,engine())
  assert.equal(data.length,2)
  assert.deepEqual(data,chains({links:[stair,back,first]},engine()))
  data.forEach(validate)
  const [one,ret]=data
  assert.equal(one.links[1],stair)
  assert.equal(one.truth[one.crossed[1]].h,-3)
  assert.equal(one.truth.at(-1).floor,'B2')
  assert.equal(ret.links[1],back)
  assert(ret.truth.slice(...ret.crossed).some(p=>p.point[0]>4))
  assert.equal(ret.truth.at(-1).floor,'B1')
})
test('Engine crossing at centre takes precedence over the legacy next-frame label',()=>{
  const rows={links:[first,exit]}
  const current=chains(rows,engine()).find(x=>x.links[0]===first)
  const legacy=chains(rows,engine({instrument:false})).find(x=>x.links[0]===first)
  validate(current)
  assert.deepEqual(current.crossed.map(i=>current.truth[i].point[0]),[0,10])
  assert.deepEqual(legacy.crossed,current.crossed.map(i=>i+1))
  assert.equal(chains(rows,engine({wrongBank:true})).length,0)
})
test('A blocked diagonal takes a validated bend; fully closed or fare-leaking alternatives are refused',()=>{
  const map={links:[first,stair]}
  const [bend]=chains(map,engine({wall:(x,z)=>Math.abs(x-4)<.1&&z<2.5}))
  validate(bend)
  assert(bend.truth.some(x=>x.point[0]===1&&x.point[2]===4))
  assert.equal(chains(map,engine({wall:x=>Math.abs(x-4)<.1})).length,0)
  assert.equal(chains(map,engine({barrier:true})).length,0)
})
test('A segment reset cannot turn a failed continuous walk into a valid chain',()=>{
  const walk=engine()
  const probe=(origin,points)=>origin.point[0]<0&&points.at(-1)[0]>5?null:walk(origin,points)
  assert.equal(chains({links:[first,stair]},probe).length,0)
})
test('No unregistered reverse, wrong fare, different floor, or unverified second observation',()=>{
  const map={links:[first,{...stair,eligible:false},{...stair,from:{...stair.from,paid:false}},
    {...stair,from:{...stair.from,floor:'B2'}},{...stair,from:{...stair.from,point:[7,4,4]}}]}
  assert.deepEqual(chains(map,engine()),[])
})
test('Vertical control cases respect the single-leg speed caps and height sign',()=>{
  for(const kind of ['stairs','elevator','escalator']){
    const second={...stair,kind,to:end(7,4,true,'1F',3.9,null)}
    const [s]=chains({links:[first,second]},engine())
    validate(s)
    assert(Math.abs(s.truth[s.crossed[1]].h-3.9)<1e-12)
    const legs=s.truth.filter(x=>x.category===kind)
    assert(legs.length>=Math.ceil(3.9/(kind==='elevator'?.55:.22)))
  }
})

// Opt-in tests inspect local data only and emit counts, never coordinates.
if(process.env.JIHAGIL_CHAIN_LOCAL==='1'){
  function inspect(map,probe){
    const data=chains(map,probe),counts={}
    for(const s of data){
      validate(s)
      const [a,b]=s.links
      const k=a.physicalId===b.physicalId?'return':b.kind
      counts[k]=(counts[k]??0)+1
      const n=b.kind==='gate'?s.truth.length:s.truth.findIndex(e=>e.category===b.kind)
      const trace=probe(s.origin,s.truth.slice(7,n).map(e=>e.point))
      assert(trace)
      assert.deepEqual(trace.hits.map(h=>h.index+7),s.crossed.slice(0,b.kind==='gate'?2:1))
      assert.deepEqual(trace.hits.map(h=>h.bankId),s.links.filter(l=>l.kind==='gate').map(l=>l.bankId))
    }
    assert(data.length<=2*new Set(map.links.filter(l=>l.kind==='gate'&&l.eligible).map(l=>l.physicalId)).size)
    console.log(map.station,JSON.stringify(counts))
    return data.length
  }
  test('Actual Android-menu map engines and strict gate instrumentation',async()=>{
    const {strictMobile}=await import('./strict_probe.mjs')
    const {stations}=await import('./stations.mjs')
    let n=0
    await stations((map,_,cfg)=>{assert(inspect(map,strictMobile(cfg,map))>0);n++})
    assert.equal(n,3)
  })
  test('PC physical grid callback and strict gate instrumentation',async()=>{
    const {strictPC}=await import('./strict_probe.mjs')
    const {extended}=await import('./maps/pc.mjs')
    const {fileURLToPath}=await import('node:url')
    const root=fileURLToPath(new URL('../../station-guide/',import.meta.url))
    let n=0
    for await(const _ of extended(root,'st-1919',(app,data,map)=>{
      n+=inspect(map,strictPC(app,data,map))
    })){}
    assert(n>0)
  })
}
