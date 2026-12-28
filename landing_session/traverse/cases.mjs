import assert from 'node:assert/strict'
import {scene,distance,names as extension} from '../arrival/scenes.mjs'
import {stimulus,reference} from '../velocity/station.mjs'

export const core=[...reference().profiles,'extraSlow']
export const stress=['lower','higher','almost','roundtrip']
export {extension}
function signal(link,name){
  if(name!=='extraSlow')return stimulus(link,name)
  const a=link.from.point
  const point=link.to.point.map((x,i)=>i===1?x:a[i]+1.6*(x-a[i]))
  return stimulus({from:link.from,to:{point}},'slow')
}
function input(cfg,link,name){
  const reverse=name==='almost'||name==='roundtrip'
  const s=scene(cfg,link,reverse?'nearBack':'biased')
  const a=link.from.point,b=link.to.point,dy=b[1]-a[1]
  const duration=Math.max(200,Math.ceil(distance(a,b)*(name==='almost'?.94:1)/.6*2)*20)
  const end=160+duration,last=reverse?end+160+duration:end
  // Same waveform as the extension, except for true turn and pressure amplitude.
  const events=[]
  const scale={lower:.92,higher:1.08,almost:.94,roundtrip:1}[name]
  for(let i=1;i<=(last+200)/4;i++){
    const rows=[]
    for(let j=i*4-3;j<=4*i;j++){
      const t=j/40,ns=j*25e6,angle=reverse?Math.PI*Math.min(1,Math.max(0,(j-end-140)/20)):0
      const moving=j>160&&j<end||j>end+160&&j<last
      const z=9.81+(moving?1.6*Math.sin(2*Math.PI*t*1.6):0)
      const f=Math.max(0,Math.min(1,(j-160)/duration,reverse?(last-j)/duration:1))
      const p=1e5*Math.exp(-scale*f*dy/8434.5)
      const w=reverse&&j>end+140&&j<=end+160?-2*Math.PI:0
      for(const [id,v] of [['acc',[0,0,z]],['gyro',[0,0,w]],['rotation',[0,0,-Math.sin(angle/2),Math.cos(angle/2)]],['baro',[p]]])
        rows.push([ns,ns,id,v])
    }
    events.push({token:1,kind:'batch',untilNs:i*1e8,rows})
  }
  const heading=Math.atan2(b[2]-a[2],b[0]-a[0])
  assert(Math.abs(heading+(reverse?0:Math.PI/90)-s.input.heading)<1e-6)
  return {from:link.from,input:{events,heading},end:end*25,last:last*25}
}

export function* cases(cfg,link){
  for(const name of core){
    const raw=signal(link,name)
    yield [name,{start:link.from,input:raw,finish:(raw.duration+4)*1000}]
  }
  for(const name of extension)yield [name,scene(cfg,link,name)]
  for(const name of stress){
    const s=input(cfg,link,name)
    yield [name,{...s,start:s.from,finish:s.end}]
  }
}
