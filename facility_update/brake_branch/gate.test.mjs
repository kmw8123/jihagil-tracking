import assert from 'node:assert/strict'
import test from 'node:test'
import {register,exitCompatible} from './gate.mjs'

function fixture(){
  const n=(id,x,y,floor)=>({id,point:[x,y,0],floor,paid:false})
  const a=n(0,0,0,0), b=n(1,9,0,0), c=n(2,9,4,1), d=n(3,12,4,1)
  const walk=(a,b)=>({a,b,len:b.point[0]-a.point[0],axis:[1,0],kind:'walk'})
  const approach=walk(a,b),out=walk(c,d)
  const lift={kind:'elevator',a:b,b:c,link:{directionId:'up',directionKnown:true,eligible:true}}
  const landings=[lift]
  const graph={next:q=>q===a?[approach]:q===b?landings:q===c?[out]:[]}
  const p={arc:approach,s:8,point:[8,0,0],floor:0,paid:false,since:8,speedSD:.1,
    queue:[],cost:0,key:'history'}
  const check=(beam=[p],axis=[1,0],h=0)=>register(graph,beam,axis,h)
  return {p,graph,lift,landings,check}
}

test('insufficient weight and ambiguous history hold',()=>{
  const {check,p}=fixture()
  assert.ok(check().permits[1])
  const fraction=cost=>check([p,{...p,queue:[{}],cost}]).permits[1]
  assert.ok(fraction(Math.log(4)))
  assert.equal(fraction(Math.log(3)),undefined)
  assert.deepEqual(check([p,{...p,key:'another',cost:3}]).permits,{})
  assert.deepEqual(check([p],[-1,0]).permits,{})
  assert.deepEqual(check([p],[0,1]).permits,{})
  assert.deepEqual(check([p],[1,0],1).permits,{})
  assert.deepEqual(check([p],[1,0],NaN).permits,{})
  for(const patch of [{cross:{}},{queued:true,queue:[{}]},{since:0},{paid:true},
                      {floor:1},{lift:{}},{arrival:{}},{cost:NaN}])
    assert.deepEqual(check([{...p,...patch}]).permits,{})
})

test('ambiguous same direction and unverified links hold',()=>{
  const {check,lift,landings}=fixture()
  landings.push({...lift,link:{...lift.link,directionId:'other'}})
  assert.deepEqual(check().permits,{})
  landings.pop()
  for(const patch of [{simulationOnly:true},{observationOnly:true},{eligible:false},
                      {directionKnown:false},{directionId:null}]){
    const save=lift.link
    lift.link={...save,...patch}
    assert.deepEqual(check().permits,{})
    lift.link=save
  }
})

test('exit compatibility uses matching token, direction, stable altitude and movement',()=>{
  const {check,graph}=fixture()
  const reserve=check(), heights=[0,1,2,3,4,4,4,4],token=reserve.permits[1]
  const ok=(h=heights,d=[.5,0],t=token,s=1)=>exitCompatible(reserve,s,t,h,d,graph)
  assert.ok(ok())
  assert.ok(!ok(heights,[.5,0],'other'))
  assert.ok(!ok(heights,[.5,0],token,-1))
  for(const d of [[-.5,0],[0,0],[0,.2],[2,0],[NaN,0]])assert.ok(!ok(heights,d))
  for(const h of [[0,4,1,...heights],[0,1,2,3,4,4],[0,1,2,NaN,4,4,4,4],[0,1,1,1,1,1]])
    assert.ok(!ok(h))
})
