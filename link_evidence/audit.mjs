import assert from 'node:assert/strict'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {Landing} from '../landing_session/landing.mjs'
import {exercise} from '../landing_session/exercise.mjs'
import {withGangnam} from './verify.mjs'
import {landingView} from './view.mjs'

const flat=(p,q)=>Math.hypot(p[0]-q[0],p[2]-q[2])
const offset=(p,d,angle)=>[p[0]+d*Math.cos(angle),p[1],p[2]+d*Math.sin(angle)]

// Reject an unclear door even when the floor and the coarse facility type
// used in the common replay agree. Signals are ideal inputs to Landing only.
export function liftTrial(cfg,link,change=()=>{}){
  const model=new Landing(cfg,{policy:'baseline',diagnostic:false})
  const from=cfg.support(link.from),to=cfg.support(link.to)
  assert(from.grounded&&from.roundTrip&&to.grounded&&to.roundTrip)
  const dy=to.point[1]-from.point[1]
  const n=Math.max(12,Math.ceil(Math.abs(dy)/.4))
  const at={floor:link.from.floor,point:from.point.slice(),paid:link.from.paid,usable:true}
  let reason='held'
  for(let i=1;i<=n+14;i++){
    const seconds=i*.5,f=Math.max(0,Math.min(1,(i-6)/n))
    const direction=f>.0&&f<1?Math.sign(dy):0
    const liftDirection=i===6+Math.ceil(.8*n)?direction:0
    const obs={updated:true,seconds,baseSeconds:1.5,pressureSeconds:seconds,
      pressureReady:true,heightM:dy*f,direction,liftDirection,
      liftEvents:liftDirection?[{direction,decisionTime:seconds,deliveredMs:seconds*1000}]:[]}
    const packet={ms:i*500,motion:'stopped',delta:[0,0]}
    change(at,packet,obs,i)
    const result=model.step(at,packet,obs)
    if(result.state==='arrived'){
      const match=result.link.id===link.id&&result.link.kind==='elevator'&&
        result.end.floor===link.to.floor&&result.end.paid===link.to.paid&&
        flat(result.end.point,to.point)<.05&&Math.abs(result.end.point[1]-to.point[1])<.05
      return match?'arrived':'wrong'
    }
    if(result.state==='intermediate'||result.state==='unsupported')reason=result.state
  }
  return reason
}

function control(cfg,link){
  let count=0
  const deny=(change,other=cfg)=>{
    assert(!['arrived','wrong'].includes(liftTrial(other,link,change)),'negative control admitted')
    count++
  }
  deny(at=>at.paid='line2')
  deny(at=>at.floor='B4')
  deny(at=>at.usable=false)
  deny(at=>at.afterPaid='line2')
  deny(at=>at.point=offset(link.from.point,1.21,0))
  deny((at,packet,obs)=>{obs.liftDirection=0;obs.liftEvents=[]})
  deny((at,packet,obs)=>{for(const e of obs.liftEvents)e.deliveredMs-=500})
  deny((at,packet,obs)=>{obs.direction*=-1;obs.heightM*=-1})
  deny((at,packet,obs,i)=>{if(i>=14)obs.baseSeconds=7})
  for(const patch of [{directionKnown:false},{simulationOnly:true},{provenance:'inferred'},
    {to:{...link.to,paid:'line2'}}])
    deny(()=>{},{...cfg,links:cfg.links.map(l=>l===link?{...l,...patch}:l)})
  // Mask support only during the detector call. The independently prepared
  // reference still uses the original, walkable endpoint.
  const blocked={...link,to:{...link.to}}
  deny(()=>{},{...cfg,links:cfg.links.map(l=>l===link?blocked:l),
    support:end=>end===blocked.to?{grounded:false,roundTrip:false}:cfg.support(end)})
  return count
}

function boundary(cfg,link){
  const e=link.from,origin=cfg.support(e).point
  let refused=0,walks=0
  for(const distance of [.3,.7,1.05])for(let k=0;k<16;k++){
    const point=offset(origin,distance,k*Math.PI/8)
    let local
    try{local=cfg.probe({...e,point})}catch(err){
      if(err.message!=='Unsupported origin')throw err
    }
    if(!local||flat(local.point,point)>.05||Math.abs(local.point[1]-point[1])>.15){
      // These are real displaced/unsupported starts on the existing mesh.
      // Keep them inside the radius to isolate the accessibility check.
      const outcome=liftTrial(cfg,link,at=>at.point=point)
      assert(!['arrived','wrong'].includes(outcome),'invalid approach admitted')
      refused++
      continue
    }
    if(distance!==1.05)continue
    let p=local.point,ok=true
    for(let j=1;j<=22;j++){
      const target=offset(origin,Math.abs(11-j)*distance/11,k*Math.PI/8)
      const q=local.walk(p,target,e.floor)
      if(!q||local.paid()!==e.paid||flat(q,target)>.025||Math.abs(q[1]-p[1])>.3){
        ok=false
        break
      }
      p=q
    }
    if(ok)walks++
  }
  assert(walks>0,'no valid 1.05 m approach and departure')
  return {refused,walks}
}

function strict(config){
  // The common harness computes additional diagnostics. Only its strict and
  // negative-control counters are returned and used for decisions here.
  const r=exercise([{compare:config}])
  const mode=kind=>r['gangnam_'+kind+'_strict_hit']??0
  const out={arrived:r.strict_hit,held:r.strict_held,wrong:r.directions-r.strict_hit-r.strict_held,
    stairs:mode('stairs'),escalators:mode('escalator'),lifts:mode('elevator'),
    controlsHeld:r.flat_held+r.opposite_held+r.drop_held+r.noLift_held}
  assert.equal(out.wrong,0)
  assert.equal(out.controlsHeld,318)
  return out
}

export async function audit(root){
  return withGangnam(root,async({config,evidence})=>{
    const original=JSON.stringify(config.links)
    const links=await landingView(config.links,evidence)
    const compare={...config,links}
    const before=strict(config),after=strict(compare)
    assert.equal(before.arrived,20)
    assert.equal(after.arrived,24)
    const stairs={},lifts={},bounds={rejectedStarts:0,successfulRoundTrips:0,additionalControlsHeld:0}
    for(let i=0;i<links.length;i++){
      const link=links[i],old=config.links[i]
      if(link.kind==='stairs'){
        assert(link.simulationOnly||link.provenance==='inferred')
        assert(!link.observationOnly)
        const a=compare.support(link.from),b=compare.support(link.to)
        assert(a.roundTrip&&b.roundTrip)
        stairs[link.id]={reason:link.simulationOnly?'simulationOnly':'inferred',
          axialFrom:a.axial,axialTo:b.axial}
      }
      if(link.kind!=='elevator')continue
      const was=liftTrial(config,old),now=liftTrial(compare,link)
      const expected=link.id.startsWith('ev-exit8:')?'unsupported':
        /^ev-exit[36]:/.test(link.id)&&link.to.floor==='B1'?'intermediate':'arrived'
      assert.equal(now,expected,link.id)
      assert.equal(was,link.observationOnly?'unsupported':expected,link.id)
      lifts[link.id]=[was,now]
      if(!link.observationOnly)continue
      bounds.additionalControlsHeld+=control(compare,link)
      const {refused,walks}=boundary(compare,link)
      bounds.rejectedStarts+=refused
      bounds.successfulRoundTrips+=walks
    }
    assert(bounds.rejectedStarts>0)
    assert.equal(Object.keys(stairs).length,22)
    assert.equal(Object.keys(lifts).length,30)
    assert(original===JSON.stringify(config.links),'original inventory mutated')
    return {synthetic:true,integratedSensors:false,appChanged:false,fieldVerified:false,
      strict:{before,after},doorReplay:lifts,heldStairs:stairs,bounds}
  })
}
if(process.argv[1]&&pathToFileURL(resolve(process.argv[1])).href===import.meta.url)
  console.log(JSON.stringify(await audit(process.argv[2]),null,2))
