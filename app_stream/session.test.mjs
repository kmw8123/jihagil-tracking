import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {Bridge,Comparator,planarUnit} from './receiver.mjs'
import {comparison} from './session.mjs'
import {TimeModel} from '../temporal_live/live.mjs'

const weights=new TimeModel(JSON.parse(readFileSync(new URL('../temporal_vote/time.json',import.meta.url),'utf8')))
const model=()=>({pace:{predict:()=>1.15},weights})
const station='st-0222',token=3
const surface=()=>({point:[1,0,1],paid:()=>false,walk:(_,to)=>to})
const create=()=>({...model(),heading:0,unit:planarUnit(station,[1,0,1],{code:-1,name:'B1'},surface())})
const start={token,kind:'start',baro:false}
function sample(){
  const rows=[]
  for(let k=1;k<=20;k++){
    const t=k*25e6
    for(const [c,v] of [['rotation',[0,0,0,1]],['acc',[0,0,9.81+(k%2?1:-1)]],['gyro',[0,0,0]]])
      rows.push([t,t+5e6,c,v])
  }
  return {token,kind:'batch',untilNs:510e6,rows}
}
const tick=(untilNs,rows=[])=>({token,kind:'batch',untilNs,rows})
test('start is explicit and once only; wrong tokens cannot affect the walk',()=>{
  let n=0
  const a=new Bridge({token,station,create(){n++;return create()}})
  a.accept({...start,token:2})
  assert.equal(n,0)
  a.accept(start)
  a.accept({kind:'stop',token:4})
  assert(a.running)
  const [p]=a.accept(sample())
  assert.equal(p.status,'mapped')
  assert(p.step>0)
  assert.throws(()=>a.accept(start))
  assert(a.closed)
  assert.deepEqual(a.accept(sample()),[])
  assert.equal(n,1)
})
test('malformed batches and reversed clocks end the stream; no fabricated fixes',()=>{
  for(const event of [tick(1),tick(5,[[5,6,'acc',[0,0,0]]]),tick(5,[[0,1,'gyro',[0,0,0]]]),
                     tick(7,[[3,4,'baro',[1e5]]]),tick(7,[[3,4,'route',[1,0,0]]]),tick(31e9)]){
    const a=new Bridge({token,station,create})
    a.accept(start);a.accept(tick(1))
    assert.throws(()=>a.accept(event))
    assert(a.closed)
  }
})
test('missing stays missing and a late receipt never backfills a published tick',()=>{
  const a=new Bridge({token,station,create})
  a.accept(start)
  const [x]=a.accept(tick(510e6))
  assert.equal(x.status,'missing')
  assert.equal(x.step,0)
  a.accept(tick(560e6,[[490e6,550e6,'gyro',[0,0,0]]]))
  assert.equal(a.late,1)
  a.end()
})
test('do not compare translated, future, unmapped, stale or out-of-range GPS',()=>{
  const c=new Comparator(token,(x,z)=>({x,z}))
  const fix={latitude:4,longitude:5,accuracy:8}
  const packet={token,fix,motionNs:500e6,receivedNs:505e6}
  const row={status:'mapped',point:[1,0,1],ms:500,receivedNs:510e6}
  assert.equal(c.observe({...packet,token:4}),false)
  assert.equal(c.observe({...packet,fix:{...fix,accuracy:36}}),false)
  assert(c.observe(packet))
  assert.equal(c.observe(packet),false)
  assert.equal(c.difference(row,true),null)
  assert.equal(c.difference({...row,status:'unresolved'}),null)
  assert.equal(c.difference({...row,ms:400}),null)
  assert.equal(c.difference({...row,receivedNs:500e6}),null)
  assert.equal(c.difference({...row,ms:2000,receivedNs:2010e6}),null)
  assert.equal(c.difference(row),5)
})
test('collision constraints are consulted at every segment and do not mutate the caller',()=>{
  const point=[0,0,0]
  let calls=0
  const u=planarUnit(station,point,{code:1,name:'1F'},
      {paid:()=>false,walk:(_,to)=>{calls++;return to[0]>.31?null:to}})
  assert(u.move(1.5,0))
  assert.equal(calls,3)
  assert.deepEqual(point,[0,0,0])
  assert.equal(u.point[0],.3)
  assert.throws(()=>u.move(0,2))
})
function simulation(){
  const flags=[],frames=[],host=new EventTarget()
  host.document=Object.assign(new EventTarget(),{documentElement:{dataset:{}},hidden:false})
  host.StationMotion={start:n=>flags.push('on'+n),stop:n=>flags.push('off'+n)}
  const fire=(type,detail)=>host.dispatchEvent(new CustomEvent('station-'+type,{detail}))
  const view={offer(f){this.start=f},show(q){frames.push(q)},close(){flags.push('closed')}}
  const close=comparison(token,{key:'gangnam',floor:'B1',open:surface},model,
    (key,x,z)=>{assert.equal(key,'gangnam');return {x,z}},view,host)
  return {flags,frames,host,fire,view,close}
}
test('opt-in, callback ordering, split clocks, private metrics, pause and teardown',()=>{
  const {flags,frames,host,fire,view,close}=simulation()
  fire('location',{token:8,status:'GPS 위치를 찾고 있어요'})
  assert.equal(view.start,undefined)
  fire('location',{token,status:'GPS 위치를 찾고 있어요'})
  view.start(NaN);view.start(-1);view.start(360)
  assert.deepEqual(flags,[])
  view.start(0);view.start(10)
  assert.deepEqual(flags,['on3'])
  fire('motion',start)
  fire('location',{token,motionNs:500e6,receivedNs:505e6,fix:{latitude:2,longitude:3,accuracy:5}})
  fire('motion',sample())
  assert.equal(frames.length,1)
  assert(Number.isFinite(frames[0].separation))
  assert.deepEqual(Object.keys(frames[0]).sort(),['level','ms','separation','status'])
  host.document.hidden=true
  host.document.dispatchEvent(new Event('visibilitychange'))
  fire('motion',tick(1010e6))
  close()
  assert.equal(frames.length,1)
  assert.deepEqual(flags,['on3','closed','off3'])
})
test('native refusal and invalid input leave no position subscription',()=>{
  for(const denied of [false,true]){
    const {flags,frames,fire,view}=simulation()
    fire('location',{token,status:'GPS 위치를 찾고 있어요'})
    view.start(0)
    if(denied)fire('motion',{token,kind:'unavailable'})
    else {fire('motion',start);fire('motion',tick(-1))}
    fire('motion',sample())
    assert.equal(frames.length,0)
    assert.equal(flags.includes('closed'),true)
    assert.equal(flags.includes('off3'),!denied)
  }
})
