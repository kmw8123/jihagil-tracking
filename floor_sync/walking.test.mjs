import test from 'node:test'
import assert from 'node:assert/strict'
import {fileURLToPath} from 'node:url'
import {cellSurface} from '../station_system/tracking.mjs'
import {json} from '../station_system/source.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
const model=new TimeModel(json(fileURLToPath(new URL('../temporal_vote/time.json',import.meta.url))))
const app={stationFloorLabel:(_,level)=>level}
import {WalkingSync,corridor} from './walking.mjs'
import {RestartSync} from './pause.mjs'
import {MapLift} from '../lift_map/adapter.mjs'
import {AlignedMapLift} from '../lift_map/aligned.mjs'

// Walkable L-shaped corridor. No vertical graph link, only adjacent treads.
function elbow({closed=false,gate=false}={}){
  const xyz=i=>[Math.min(i,15)/10,i>=20?.14:0,Math.max(0,i-15)/10]
  const index=(x,z)=>Math.round((x+z)*10)
  const nearest=([x,,z])=>index(x,z)
  const step=(i,x,z)=>{
    for(const j of [i+1,i-1]){
      if(j<0||j>36||(closed&&j>=20))continue
      const [a,,b]=xyz(i),[u,,v]=xyz(j)
      if(Math.round(10*(u-a))===x&&Math.round(10*(v-b))===z)return j
    }
    return -1
  }
  return {pitch:.1,data:{count:37,station:'fixture',gates:[{}]},xyz,nearest,
    blockers:new Set(),floor:i=>i>=20?'B2':'B1',step,
    walk(w,dx,dz,len){
      if(!len)return w
      const x=w.point[0]+dx*len/Math.hypot(dx,dz),z=w.point[2]+dz*len/Math.hypot(dx,dz)
      const i=index(x,z)
      if(i<0||i>36||(closed&&i>=20)||Math.hypot(x-xyz(i)[0],z-xyz(i)[2])>.051)return w
      return {...w,point:[x,xyz(i)[1],z],i,paid:gate&&i>=18?0:w.paid}
    }}
}
function session(Type,options={},lift=null){
  const map=elbow(options),s=cellSurface(app,map,0)
  const t=new Type(model,s,0,app,map,lift)
  let x=0,z=0
  const tick=(i,l,deltaMs=0,missing=false)=>{
    const [a,,b]=map.xyz(i)
    const ms=t.index*500,delta=[a-x,b-z],grid=t.index%2?null:{tick:t.index,candidates:[]}
    x=a;z=b
    return t.step({station:s.id,ms,sensorMs:missing?null:ms-deltaMs,delta,base:[x,z,l],reference:l,grid})
  }
  tick(0,-1);tick(5,-1);tick(10,-1)
  return {s,t,tick,map}
}
test('a turn can be proven before the level changes without a route',()=>{
  for(const opt of [{},{closed:true},{gate:true}]){
    const {s,map,tick}=session(WalkingSync,opt)
    const open=!opt.closed&&!opt.gate
    assert.equal(corridor(app,map,s,-2,.5,0),open)
    assert.equal(corridor(app,map,s,-3,.5,0),false)
    assert.equal(tick(15,-2).status,'level_pending')
    if(open){
      assert.deepEqual(s.point,[1.5,0,0])
      assert.equal(tick(20,-2).status,'level_pending')
      assert.equal(tick(25,-2).status,'mapped')
      assert.equal(s.floor,'B2')
    }else assert.deepEqual(s.point,[1,0,0])
  }
})
test('stopping at a level change rejects motion but permits a new departure',()=>{
  for(const Type of [WalkingSync,RestartSync]){
    const {s,tick}=session(Type)
    tick(15,-1)
    for(let i=0;i<12;i++)assert(!tick(15,-2).approach)
    assert.deepEqual(s.point,[1.5,0,0])
    assert.equal(tick(20,-2).status,'level_pending')
    assert.equal(tick(25,-2).status,Type===RestartSync?'mapped':'level_pending')
  }
})
test('repeated clocks, implausible jumps and sensor gaps cannot prove a turn',()=>{
  for(const kind of ['gap','duplicate','jump','wrong']){
    const {tick,s}=session(RestartSync)
    const r=tick(kind==='jump'?33:15,kind==='wrong'?-4:-2,kind==='duplicate'?500:0,kind==='gap')
    assert(!r.approach)
    assert.equal(r.status,kind==='gap'?'missing':'level_pending')
    assert.deepEqual(s.point,[1,0,0])
  }
})
test('preserve lift decisions near a door and continue on stairs elsewhere',()=>{
  for(const Type of [MapLift,AlignedMapLift])for(const near of [false,true]){
    const links=near?[{id:'fixture',paid:false,from:{point:[1,0,0],floor:'B1'},approachable:()=>true}]:[]
    const lift=new Type(links,{update:()=>[]})
    const {tick,s}=session(RestartSync,{},lift)
    const a=tick(15,-2)
    assert.equal(!!a.approach,!near)
    assert.equal(s.point[0],near?1:1.5)
  }
})
