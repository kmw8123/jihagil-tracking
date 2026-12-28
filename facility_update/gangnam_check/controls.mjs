// Local geometric diagnostics only. Synthetic channels never carry app mode or floor.
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {flat,gap,tangent} from './actor.mjs'
import {visitGangnam} from './run.mjs'

const reference=new URL('./summary.json',import.meta.url)
const modes=['stairs','escalator']
const upward=v=>Math.ceil(v*1e5)/1e5

// A synthetic source for isolating input interfaces. Do not treat as a measurement.
// The avatar uses 4.2 m/s. Play all samples three times slower. Keep actual app frames.
// No facility direction, step counter, route ID, paid state or floor in observations.
export function synthetic(trace){
  assert.equal(trace[0].sec,0)
  const obs=[],labels=[]
  let j=0,prev=trace[0].point
  for(let ms=0;ms<=Math.ceil(trace.at(-1).sec*6)*500;ms+=500){
    while(j+1<trace.length&&trace[j+1].sec*3000<=ms+1e-7)j++
    const {point:p,floor,kind,land,paid}=trace[j]
    obs.push({ms,dX:p[0]-prev[0],dZ:p[2]-prev[2],hPa:1000*Math.exp((trace[0].point[1]-p[1])/8434.5)})
    labels.push({xyz:p.slice(),floor,paid,inside:kind!=='walk'&&!land})
    prev=p
  }
  assert.equal(j,trace.length-1)
  return {obs,labels}
}
function checkAxes({inventory,c}){
  const result={}
  for(const kind of modes){
    let count=0
    for(const l of inventory.links.filter(q=>q.kind===kind)){
      const src=c.map.connectors.find(q=>q.id===l.id)
      for(const [e,d] of [[l.from,0],[l.to,Infinity]]){
        const {x,z}=tangent(src,d),r=Math.hypot(x,z)
        assert.ok(Math.hypot(x/r-e.axis[0],z/r-e.axis[1])<1e-7,'terminal axis differs')
        count++
      }
    }
    result[kind]=count
  }
  return result
}
export async function check(){
  const audit={axes:null,walks:0,walkFrames:0,floorChanges:0,sameLevelLandings:0,gateChanges:0,
    stillFrames:0,maxStill:0,maxFlat:0,maxVertical:0,flatOverBudget:0,spatialOverBudget:0,
    samples:0,inside:0,relabeledEqual:0,maxSampleHorizontal:0}
  const report=await visitGangnam(({world,trace,events})=>{
    audit.axes??=checkAxes(world)
    const speed=world.api.POSITION_LAB_SPEEDS.walk
    assert.equal(speed,4.2)
    const transitions=new Map(events.map(e=>[e.frame,e.kind]))
    assert.equal(transitions.size,events.length)
    let still=0
    audit.walks++
    for(let i=1;i<trace.length;i++){
      const a=trace[i-1],b=trace[i]
      const dt=b.sec-a.sec
      assert.ok(dt>0&&dt<=1/30+1e-8)
      assert.equal(a.paid!==b.paid,transitions.get(i)==='gate')
      if(a.paid!==b.paid)audit.gateChanges++
      if(b.land){
        assert.equal(transitions.get(i),b.kind)
        if(a.floor!==b.floor)audit.floorChanges++
        else audit.sameLevelLandings++
      }else assert.equal(a.floor,b.floor)
      if(b.kind!=='walk'){still=0;continue}
      audit.walkFrames++
      const dist=flat(a.point,b.point),dy=Math.abs(a.point[1]-b.point[1])
      audit.maxFlat=Math.max(audit.maxFlat,upward(dist))
      audit.maxVertical=Math.max(audit.maxVertical,upward(dy))
      if(dist>speed*dt+.025)audit.flatOverBudget++
      if(gap(a.point,b.point)>speed*dt+.025)audit.spatialOverBudget++
      if(dist<1e-6){audit.stillFrames++;still++;audit.maxStill=Math.max(audit.maxStill,still)}
      else still=0
    }
    const {obs,labels}=synthetic(trace)
    const other=synthetic(trace.map(({point,sec})=>({point,sec}))).obs
    assert.ok(JSON.stringify(obs)===JSON.stringify(other),'label leakage')
    audit.relabeledEqual++
    audit.inside+=labels.filter(q=>q.inside).length
    audit.samples+=obs.length
    for(const q of obs){
      assert.ok(Number.isFinite(q.hPa)&&q.hPa>0)
      audit.maxSampleHorizontal=Math.max(audit.maxSampleHorizontal,upward(Math.hypot(q.dX,q.dZ)))
    }
  })
  assert.deepEqual(report,JSON.parse(readFileSync(reference)),'inconsistent replay')
  assert.equal(audit.walkFrames,report.routes.steps)
  assert.equal(audit.gateChanges,report.routes.completed)
  return audit
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  try{
    const audit=await check()
    writeFileSync(new URL('controls.json',import.meta.url),JSON.stringify(audit,null,2)+'\n')
    console.log(JSON.stringify(audit))
  }catch(e){
    console.error(e.name,e.code??'',e.stack?.split('\n').filter(l=>l.trim().startsWith('at ')).slice(0,4))
    process.exitCode=1
  }
}
