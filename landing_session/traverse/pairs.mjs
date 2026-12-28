import {stations} from '../arrival/harness.mjs'
import {distance,scene} from '../arrival/scenes.mjs'
import {cases} from './cases.mjs'
import {project,restore,pin,read,here} from './cache.mjs'
import {replay} from './replay.mjs'
import {Confirmation} from '../arrival/confirm.mjs'
import {DelayedWalk} from './delayed.mjs'
import {Traversal} from './traversal.mjs'
import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'

// Same phone samples until the turn. In the second interpretation the user
// finished the flight with a pressure scale error and walks on the landing.
// There is no causal evidence to choose between these during the stop.
function forward(s){
  const common=(s.finish+3500)/100
  const events=s.input.events.slice(0,common)
  const p=events.at(-1).rows.at(-1)[3][0]
  assert.equal(events.at(-1).rows.at(-1)[2],'baro')
  for(let i=common+1;i<=common+85;i++){
    const rows=[]
    for(let j=i*4-3;j<=4*i;j++){
      const ns=j*25e6,z=9.81+(j>(common+5)*4&&j<(common+35)*4?1.6*Math.sin(2*Math.PI*1.9*j/40):0)
      for(const [id,v] of [['acc',[0,0,z]],['gyro',[0,0,0]],['rotation',[0,0,0,1]],['baro',[p]]])rows.push([ns,ns,id,v])
    }
    events.push({token:1,kind:'batch',untilNs:i*1e8,rows})
  }
  return {events,heading:s.input.heading}
}
const methods={base:null,confirm:Confirmation,traverse:Traversal,delayed:DelayedWalk}
const report={fieldVerified:false,synthetic:true,source:Object.fromEntries(['pairs.mjs','delayed.mjs','traversal.mjs','cache.json','session.mjs','replay.mjs'].map(f=>[f,pin(f)])),stations:{},total:{}}
await stations((key,cfg,links)=>{
  const station=report.stations[key]={}
  for(const [i,link] of links.entries()){
    const path=scene(cfg,link,'straight')
    if(path.excluded)continue
    const s=new Map(cases(cfg,link)).get('almost')
    const input=forward(s),data=project(cfg,s.start,input),old=restore(key,i,'almost',input.heading)
    const stop=s.finish+3500,cut=rows=>rows.filter(r=>r.receivedNs<=stop*1e6+1e7)
    assert.deepEqual(cut(data),cut(old))
    const target=path.label(path.finish+3000)
    for(const [method,Detector] of Object.entries(methods)){
      const back=replay(cfg,s.start,input.heading,Detector,old)
      const go=replay(cfg,s.start,input.heading,Detector,data)
      assert.deepEqual(cut(back.output),cut(go.output))
      const a=back.output.at(-1),b=go.output.at(-1)
      const changed=back.diag.transitions.length>0
      const home=!changed&&back.output.some(r=>r.rejoined&&r.ms>=s.last)&&a.status==='mapped'&&
        a.floor===s.start.floor&&distance(a.point,s.start.point)<=5
      const arrived=go.diag.transitions.length===1&&go.diag.transitions[0]===link&&
        b.status==='mapped'&&b.floor===target.floor&&distance(b.point,target.point)<=5
      for(const g of [station,report.total]){
        const r=g[method]??={pairs:0,prefixChange:0,backFalse:0,backHome:0,forward5:0,forward3:0,both:0}
        r.pairs++;r.prefixChange+=+cut(go.output).some(q=>q.transition);r.backFalse+=+changed
        r.backHome+=+home;r.forward5+=+arrived;r.forward3+=+(arrived&&distance(b.point,target.point)<=3)
        r.both+=+(home&&arrived)
      }
    }
  }
})
console.log(report.total)
if(process.argv.includes('--save'))writeFileSync(here('pairs.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'})
else if(!process.argv.includes('--preview'))assert.deepEqual(report,read('pairs.json'))
