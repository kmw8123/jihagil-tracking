import assert from 'node:assert/strict'
import {distance,shift,vector,dot} from '../surface.mjs'
import {safe} from '../approach_graph/offset.mjs'
import {open} from './history.mjs'
import {fullMap} from '../corridor_graph/map.mjs'

// For generation only. Capture the actual vertical profiles by resampling
// the same 30 Hz game animation. Keep the profile table off the graph.
const timeline=new WeakMap()
export function compile(c,api,map,probe){
  const graph=fullMap(c,api,map,probe)
  const lifts=new Set()
  for(const l of map.links.filter(l=>l.kind==='elevator'&&l.eligible&&l.directionKnown)){
    for(const n of graph.at(l.from))for(const e of graph.next(n)){
      if(e.kind!=='elevator'||e.link.directionId!==l.directionId||lifts.has(e))continue
      lifts.add(e)
      const s=api.nearby(c.engine,{p:n.point,floor:n.floor,paid:n.paid,crossings:0},'lift',undefined,[0,0])
      assert.ok(s&&s.id===e.link.id)
      let t=0
      const frames=[]
      for(let j=0;j<3000;j++){
        const q=api.rideFrame({s,t,start:n.point},1/30,[0,0])
        assert.ok(q.t>t&&!q.back)
        t=q.t
        if((j+1)%15===0||q.done)frames.push(q.p[1])
        if(q.done){
          assert.ok(distance(q.p,e.b.point)<.001)
          break
        }
      }
      assert.ok(Math.abs(frames.at(-1)-e.b.point[1])<.001)
      timeline.set(e,frames)
    }
  }
  timeline.set(graph,[...lifts])
  return graph
}

function approach(edge,probe){
  const n=Math.ceil(edge.len/.55)
  const path=Array.from({length:n},(_,j)=>shift(edge.a.point,edge.axis,edge.len*(j+1)/n))
  assert.ok(safe(edge.a,path,probe))
  return path
}
export function walk(e,back=false){
  const length=back?Math.min(2,e.len):Math.min(5,e.len)
  return Array.from({length:10},(_,i)=>{
    const t=back?Math.max(0,4-Math.abs(4-i-1))/4:(i+1)/10
    return shift(e.a.point,e.axis,t*length)
  })
}
const hold=()=>[0,0]
function samples(arc,e,points,flat){
  const rows=[]
  const y=arc.a.point[1]
  const next=(delta,h)=>rows.push({delta,ms:500*rows.length,pressure:1000*Math.exp((y-h)/8434.5)})
  for(let i=0;i<7;i++)next(hold(),y)
  let prev=arc.a.point
  for(const p of points){next(vector(prev,p),p[1]);prev=p}
  for(const h of timeline.get(e))next(hold(),flat?e.a.point[1]:h)
  return rows
}
function finish(prefix,edge,path){
  const rows=prefix.slice()
  let p=edge.a.point
  for(const t of path){
    rows.push({delta:vector(p,t),ms:500*rows.length,pressure:prefix.at(-1).pressure*
      Math.exp((edge.a.point[1]-t[1])/8434.5)})
    p=t
  }
  return rows
}
export function* scenes({graph,probe},inventory){
  for(const e of timeline.get(graph)){
    const source=open(graph,e.a),outlets=open(graph,e.b)
    const many=outlets.length>1
    const opposite=outlets.some(a=>outlets.some(b=>dot(a.axis,b.axis)<-Math.SQRT1_2))
    const up=e.b.point[1]>e.a.point[1]
    assert.ok(source.length&&outlets.length)
    for(const [k,n] of Object.entries({directions:1,up:+up,down:+!up,branching:+many,
      opposite:+opposite,outlets:outlets.length,inlets:source.length}))
      inventory[k]=(inventory[k]??0)+n
    for(const entry of source){
      if(!entry.back){inventory.noReturn=(inventory.noReturn??0)+1;continue}
      const arc=entry.back,origin=arc.a
      const points=approach(arc,probe)
      const prefix=samples(arc,e,points,false)
      const flat=samples(arc,e,points,true)
      const common={origin,up,many,opposite,link:e.link,at:prefix.length-1}
      for(const edge of outlets){
        const path=walk(edge)
        assert.ok(safe(e.b,path,probe))
        const data=finish(prefix,edge,path)
        const yes={...common,edge,path,data,ride:true,level:e.b.floor}
        yield {...yes,kind:'exit'}
        yield {...yes,kind:'firstFlipped'}
        if(edge.back){
          const turn=walk(edge,true)
          assert.ok(safe(e.b,turn,probe))
          yield {...yes,kind:'back',path:turn,data:finish(prefix,edge,turn)}
          const quick=turn.map((point,i)=>i?e.b.point:point)
          assert.ok(safe(e.b,quick,probe))
          yield {...yes,kind:'quick',path:quick,data:finish(prefix,edge,quick)}
        }
        // A different physical interpretation of the exact same observations.
        const twin=path.map(p=>shift(e.a.point,vector(e.b.point,p),1))
        if(safe(e.a,twin,probe))
          yield {...yes,kind:'identical',path:twin,ride:false,level:e.a.floor}
      }
      // In the adversarial case the phone remains at the boarding level
      // while pressure follows the identical lift profile, including sign.
      for(const edge of source){
        const path=walk(edge)
        assert.ok(safe(e.a,path,probe))
        for(const kind of ['pressureOnly','flat']){
          const data=finish(kind==='flat'?flat:prefix,edge,path)
          yield {...common,kind,ride:false,edge,path,data,level:e.a.floor}
        }
      }
    }
  }
}
