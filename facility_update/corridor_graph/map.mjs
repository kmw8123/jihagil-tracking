import {distance,vector} from '../surface.mjs'
const count=(r,k)=>r[k]=(r[k]??0)+1
const side=(n,p)=>({point:p.slice(),floor:n.floor,paid:n.paid})

// Compile the full station before the first plan is even constructed.
export function compile(c,api,map,probe){
  if(!c.engine)return
  const engine=c.engine
  const outgoing=new Map(),stats={kept:{},held:{}},vertices=new Map(),arcs=[]
  function makeNode(k,p){
    if(!vertices.has(k)){
      const q={...p,id:vertices.size}
      vertices.set(k,q)
      outgoing.set(q.id,[])
    }
    return vertices.get(k)
  }
  const close=(a,b)=>distance(a,b)<1e-3&&Math.abs(a[1]-b[1])<1e-3
  function supported(a){
    const q=probe(a,[a.point])
    return q&&!q.crossings&&q.paid===a.paid&&close(q.point,a.point)
  }
  function allowRide(l,s,a,b,axis){
    if(!supported(a)||!supported(b))return false
    const lift=l.kind==='elevator'
    if(!['elevator','stairs'].includes(l.kind)||(!lift&&!axis))return false
    const v=api.nearby(engine,{floor:a.floor,p:a.point,paid:a.paid,crossings:0},
      lift?'lift':'steps',undefined,axis)
    if(!v||v.id!==s.id||v.to.floor!==b.floor)return false
    let t=0,p=a.point
    for(let j=0;j<3000;j++){
      const q=api.rideFrame({s:v,t,start:a.point},1/60,axis??[0,0])
      if(q.t<=t||q.back||Math.hypot(...q.p.map((x,i)=>x-p[i]))>.42)return false
      if(q.done)return close(q.p,b.point)
      t=q.t;p=q.p
    }
    return false
  }
  const reverse=new Map()
  for(const s of engine.spans){
    const kind=s.link.kind
    const nodes=s.points.map((p,j)=>{
      const v=!j?s.from:j===s.points.length-1?s.to:null
      return makeNode(v?v.id:'via/'+s.id+'/'+j,side(v??s.from,p))
    })
    for(const sign of s.link.oneWay?[1]:[1,-1]){
      for(let j=1;j<nodes.length;j++){
        const a=nodes[sign===1?j-1:j],b=nodes[sign===1?j:j-1]
        const len=distance(a.point,b.point),axis=len>1e-7?vector(a.point,b.point).map(x=>x/len):null
        let link=null
        if(kind!=='walk'){
          const matches=map.links.filter(l=>l.id===s.id&&l.kind===kind&&l.from.floor===a.floor&&
            l.to.floor===b.floor&&l.from.paid===a.paid&&l.to.paid===b.paid&&l.eligible&&
            l.directionKnown&&!l.simulationOnly&&!l.observationOnly&&close(l.from.point,a.point)&&close(l.to.point,b.point))
          if(nodes.length!==2||matches.length!==1){count(stats.held,kind+'-registration');continue}
          link=matches[0]
        }
        if(kind==='walk'||kind==='gate'){
          const q=probe(a,[b.point])
          if(!axis||!q||!close(q.point,b.point)||a.floor!==b.floor||q.paid!==b.paid||
              q.crossings!==+(kind==='gate')||link&&q.hits[0]?.bankId!==link.bankId){
            count(stats.held,kind+'-collision');continue
          }
        }else if(!allowRide(link,s,a,b,axis)){
          count(stats.held,kind+'-engine');continue
        }
        const e={id:arcs.length,a,b,axis,len,kind,link,back:null}
        const other=reverse.get(s.id+'/'+j+'/'+(-sign))
        if(other){e.back=other;other.back=e}
        reverse.set(s.id+'/'+j+'/'+sign,e)
        outgoing.get(a.id).push(e)
        arcs.push(e);count(stats.kept,kind)
      }
    }
  }
  const at=o=>[...vertices.values()].filter(n=>n.floor===o.floor&&n.paid===o.paid&&close(n.point,o.point))
  return {at,next:n=>outgoing.get(n.id)??[],stats}
}

export function segments(a,b){
  const n=Math.max(1,Math.ceil(distance(a,b)/48))
  return Array.from({length:n},(_,j)=>j+1===n?b:a.map((x,i)=>x+(b[i]-x)*(j+1)/n))
}

export const fullMap=(c,api,map,probe)=>compile(c,api,map,(start,path)=>{
  // Each request used by compile has exactly one target. Keep one probe
  // and one fare state across the bounded checkpoints.
  if(path.length!==1)throw Error('Expected one span')
  return probe(start,segments(start.point,path[0]))
})
