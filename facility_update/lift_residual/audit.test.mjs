import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {decision,inspectWindow,aggregate} from './audit.mjs'

const a={id:1,point:[0,0,0],floor:1,paid:false}
const b={...a,id:2,point:[2.5,0,0]}
const c={...b,id:3,point:[2.5,4,0],floor:2}
const d={...c,id:4,point:[3.5,4,0]}
const link={directionId:'rise',eligible:true,directionKnown:true,from:b,to:c}
const ride={kind:'elevator',a:b,b:c,link}
const entry={kind:'walk',a,b,len:2.5,axis:[1,0]}
const exit={kind:'walk',a:c,b:d,len:1,axis:[1,0]}
const map={next:n=>n===a?[entry]:n===b?[ride]:n===c?[exit]:[]}
const p={...a,node:a,queue:[],key:'',since:60,speedSD:.1,cost:0}
const heights=[.2,.8,1.9,2.6,3.5,4]
const status=(patch={},g=map,heading=[1,0])=>
  inspectWindow(g,link,[{...p,...patch}],0,heading,0,0,heights,[.5,0]).stage

test('no door shortcut by changing height, fare or passing a gate',()=>{
  assert.equal(status(),'offered')
  assert.equal(status({floor:2}),'floor')
  assert.equal(status({paid:true}),'fare')
  assert.equal(status({cross:{}}),'pending')
  assert.equal(status({queue:[{}]}),'pending')
  assert.equal(status({point:[0,1,0]}),'initialHeight')
  assert.equal(status({cost:100}),'negligible')
  assert.equal(status({},{next:n=>n===a?[{...entry,kind:'gate'}]:map.next(n)}),'unreachable')
})
test('path length, heading and consistency with delayed evidence are separate filters',()=>{
  assert.equal(status({since:1}),'distance')
  assert.equal(status({},map,[0,1]),'heading')
  const test=(x,s)=>inspectWindow(map,link,[p],0,[x,0],4,s,heights,[.5,0]).stage
  assert.equal(test(1,2.5),'historyBend')
  assert.equal(test(.5,.5),'historyDistance')
  assert.equal(test(2.5,2.5),'offered')
})
test('selection separates pressure, ambiguity, mass and outgoing direction',()=>{
  const hit={p,e:ride,d:2.5,sd:1},key=link.directionId
  const f=(z,h=heights,d=[.5,0])=>decision({list:[hit],total:1,...z},h,d,map,key).stage
  assert.equal(f({}),'offered')
  assert.equal(f({},[0,1,2,2.3]),'pressure')
  assert.equal(f({},[0,1,2,1,3,4]),'pressure')
  assert.equal(f({list:[hit,{...hit,p:{...p,key:'other'}}]}),'conflict')
  assert.equal(f({total:1.5}),'mass')
  assert.equal(f({},heights,[-1,0]),'exit')
})
test('no candidates at entry need not be a missed ride after delayed recovery',()=>{
  const q={site:'first',code:'v0',mode:'centre',dead:true,stage:'offered',kind:'hit',attempt:true}
  const d=aggregate([q,{...q,kind:'miss',stage:'empty',attempt:false}])
  assert.equal(d.prior,2)
  assert.equal(d.priorRecovered,1)
  assert.equal(d.missed.n,1)
  assert.equal(d.noCandidates.n,1)
})

for(const kind of ['base','fresh'])test(kind+' totals agree by movement, attempted recovery, and direction',()=>{
  const read=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)))
  const r=read(kind+'.json'),prior=read('../lift_history/'+kind+'-summary.json')
  const add=q=>Object.values(q).reduce((x,y)=>x+y,0)
  assert.equal(r.synthetic,true)
  assert.equal(r.fieldVerified,false)
  assert.equal(r.rides,904)
  assert.equal(r.routes,188)
  assert.equal(Object.keys(r.devices).length,18)
  assert.equal(r.ok+r.missed.n,r.rides)
  assert.equal(r.missed.n,add(r.missed.stage))
  assert.equal(r.missed.n,r.missedLive.n+r.missedPrior.n)
  assert.equal(r.missed.n,r.noCandidates.n+r.remaining.n)
  assert.equal(r.missedPrior.n,r.prior-r.priorRecovered)
  assert.equal(r.lost,0)
  for(const k of ['ddp_elevator','wangsimni_elevator']){
    const a=prior.groups[k],site=k.split('_')[0]
    for(const pos of ['centre','side']){
      const ref=a[pos].extended
      const group=Object.entries(r.devices).filter(([name])=>name.startsWith(site+'_')).map(([,v])=>v[pos])
      const correct=group.reduce((n,v)=>n+(v.all.hit??0),0)
      const failed=group.reduce((n,v)=>n+add(v.loss??{}),0)
      const depleted=group.reduce((n,v)=>n+add(v.prior??{}),0)
      assert.equal(ref.t.onTime,correct)
      assert.equal(ref.t.rides,correct+failed)
      assert.equal(ref.audit.priorDead,depleted)
    }
  }
  if(kind==='base')assert.equal(r.missed.n,168)
})
