// Local cache of causal sensor outputs on generated test inputs only.
// Live code still accepts the full, unmodified phone packet stream.
import {createHash} from 'node:crypto'
import {gzipSync,gunzipSync} from 'node:zlib'
import {serialize,deserialize} from 'node:v8'
import {mkdirSync,existsSync,readFileSync,writeFileSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import {stations,prior} from '../arrival/harness.mjs'
import {cases} from './cases.mjs'
import {Bridge,planarUnit} from '../../app_stream/receiver.mjs'
import {Axis} from '../../app_stream/axis.mjs'
import {Locomotion} from '../locomotion.mjs'
import {decode} from '../../stride_bridge/live.mjs'
import {levelCode} from '../../station_system/tracking.mjs'
import {TimeModel} from '../../temporal_live/live.mjs'
import {loadVertical} from '../../vertical_feed/live.mjs'

export const hash=x=>createHash('sha256').update(x).digest('hex')
export const here=f=>new URL(f,import.meta.url)
export const pin=f=>hash(readFileSync(here(f),'utf8').replaceAll('\r\n','\n'))
export const read=f=>JSON.parse(readFileSync(here(f),'utf8'))
const root=join(process.env.JIHAGIL_DATA,'vertical_modes')
function params(key,file){
  const b=readFileSync(file?join(root,file):process.argv[3])
  assert.equal(hash(b),prior.models[key])
  return b
}
export const pace=decode(params('pace'))
export const time=new TimeModel(read('../../temporal_vote/time.json'))
export const walk=JSON.parse(params('walk','landing-walk-4s-v1.json'))
export const slope=JSON.parse(params('slope','landing-slope-v1.json'))
export const vertical=await loadVertical(params('causal','lift-causal-v1.bin'),params('pressure','lift-pressure-v1.bin'))
export const ids={ddp:'st-0205',gangnam:'st-0222',wangsimni:'st-0208'}
export function unitAt(cfg,start){
  const local=cfg.open(start)
  return planarUnit(ids[cfg.key],local.point,{name:start.floor,code:levelCode(start.floor)},local)
}
export const sources=()=>Object.fromEntries(['cache.mjs','cases.mjs','../arrival/stress.mjs','../arrival/replay.mjs','../arrival/scenes.mjs','../arrival/harness.mjs','../velocity/station.mjs','../../temporal_vote/time.json','../arrival/extension.json','../arrival/replay.json','../arrival/stress.json'].map(f=>[f,pin(f)]))
const key=hash(JSON.stringify({source:sources(),models:prior.models}))
const dir=join(process.env.LOCALAPPDATA,'Jihagil','traverse-'+key.slice(0,16))
export function path(k,i,n){return join(dir,k+'-'+i+'-'+n+'.gz')}

export function project(cfg,origin,input){
  const unit=unitAt(cfg,origin)
  const classifier=new Locomotion(walk),axis=new Axis(),feed=vertical.newSession()
  const bridge=new Bridge({token:1,station:ids[cfg.key],create:()=>({unit,heading:input.heading,pace,weights:time}),
    decorate:device=>({close:()=>feed.close(),step({station,...b}){
      const e=feed.update(b)
      e.walking=classifier.update(b)
      e.axis=axis.update(b)
      const p=device.sensor.step(b)
      return {e,p,pressure:b.pressure}
    }})})
  const out=[]
  bridge.accept({token:1,kind:'start',baro:true})
  try{for(const packet of input.events)out.push(...bridge.accept(packet))}
  finally{bridge.end()}
  assert.equal(out.length,Math.floor((input.events.at(-1).untilNs-1e7)/25e7))
  return out
}
export function restore(station,index,name,heading){
  const pack=deserialize(gunzipSync(readFileSync(path(station,index,name))))
  assert.equal(pack.key,key)
  assert.equal(pack.heading,heading)
  return pack.out
}
async function build(){
  mkdirSync(dir,{recursive:true})
  const stats={synthetic:true,fieldVerified:false,key,source:sources(),models:prior.models,stations:{}}
  await stations((k,cfg,links)=>{
    const h=createHash('sha256')
    let trials=0,ticks=0
    for(const [i,link] of links.entries()){
      for(const [name,s] of cases(cfg,link)){
        if(s.excluded)continue
        const f=path(k,i,name)
        if(!existsSync(f)){
          const out=project(cfg,s.start,s.input)
          const bytes=gzipSync(serialize({key,heading:s.input.heading,out}),{level:2})
          writeFileSync(f,bytes,{flag:'wx'})
        }
        const rows=restore(k,i,name,s.input.heading)
        for(const r of rows){
          assert.equal(r.e.seconds*1e9+1e7,r.receivedNs)
          if(r.p)assert.equal(r.e.seconds*1000,r.p.ms)
        }
        h.update(JSON.stringify([i,name,rows]))
        trials++
        ticks+=rows.length
      }
    }
    const row=stats.stations[k]={trials,ticks,hash:h.digest('hex')}
    console.log(k,trials,ticks)
  })
  if(process.argv.includes('--save'))writeFileSync(here('cache.json'),JSON.stringify(stats,null,2)+'\n',{flag:'wx'})
  else assert.deepEqual(stats,read('cache.json'))
}
if(import.meta.url===pathToFileURL(resolve(process.argv[1])).href)await build()
