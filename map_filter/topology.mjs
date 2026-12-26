// Directed graph in metres. Node identity controls links even when coordinates overlap.
const wrap=x=>Math.atan2(Math.sin(x),Math.cos(x))
export function graphAdapter(input,origin){
 const nodes=new Map(),out=new Map(),index=new Map()
 const edges=input.map(([a,b,x,z,X,Z],id)=>{
    if(![a,b].every(Number.isInteger)||a===b||![x,z,X,Z].every(Number.isFinite))throw Error('Graph')
    const length=Math.hypot(X-x,Z-z)
    if(!(length>.0001))throw Error('Short edge')
    for(const [node,p,q] of [[a,x,z],[b,X,Z]]){
       const prior=nodes.get(node)
       if(prior&&Math.hypot(p-prior[0],q-prior[1])>1e-6)throw Error('Node geometry')
       nodes.set(node,[p,q])
    }
    if(index.has(a+'/'+b))throw Error('Parallel edge')
    index.set(a+'/'+b,id)
    const group=out.get(a)??[]
    group.push(id);out.set(a,group)
    return {a,b,x,z,ux:(X-x)/length,uz:(Z-z)/length,length,angle:Math.atan2(Z-z,X-x)}
 })
 for(const e of edges){
    e.reverse=index.get(e.b+'/'+e.a)
    if(e.reverse===undefined)throw Error('Missing reverse')
 }
 const pose=(i,s,initial=false)=>{
    const e=edges[i]
    if(!(s>=-1e-7&&s<=e.length+1e-7))throw Error('Outside segment')
    return {cell:i,along:s,initial,point:[e.x+e.ux*s,0,e.z+e.uz*s],level:0,paid:-1,transferred:false}
 }
 const cache=new Map()
 // Reverse Dijkstra. All edges have a reverse by construction.
 function routes(goal){
    if(cache.has(goal))return cache.get(goal)
    const distance=new Map([[goal,0]]),first=new Map(),open=new Set([goal])
    while(open.size){
       let best=Infinity,node
       for(const u of open)if(distance.get(u)<best){best=distance.get(u);node=u}
       open.delete(node)
       for(const id of out.get(node)){
         const e=edges[id],v=e.b,d=best+e.length
         if(d<(distance.get(v)??Infinity)){
            distance.set(v,d);first.set(v,e.reverse);open.add(v)
         }
       }
    }
    if(cache.size>=96)cache.delete(cache.keys().next().value)
    const r={distance,first}
    cache.set(goal,r)
    return r
 }
 function display(from,to,dx,dz){
    if(!(Math.hypot(dx,dz)>1e-8))return from
    let i=from.cell,u=from.along,j=to.cell,v=to.along,budget=.75
    const a=edges[i],b=edges[j]
    if(a.reverse===j){j=i;v=a.length-v}
    if(i===j)return pose(i,u+Math.max(-budget,Math.min(budget,v-u)))
    let opt=null
    for(const [goal,last,tail] of [[b.a,j,v],[b.b,b.reverse,b.length-v]]){
       const r=routes(goal)
       for(const [node,exit,m] of [[a.a,a.reverse,u],[a.b,i,a.length-u]]){
          const d=m+r.distance.get(node)+tail
          if(d<(opt?.d??Infinity))opt={d,exit,m,node,goal,last,tail,route:r.first}
       }
    }
    if(!opt)return null
    let {exit,m,node,goal,last,tail,route}=opt
    if(budget<=m)return pose(exit,edges[exit].length-m+budget)
    budget-=m
    while(node!==goal){
       const next=route.get(node),e=edges[next]
       if(budget<=e.length)return pose(next,budget)
       budget-=e.length;node=e.b
    }
    return pose(last,Math.min(tail,budget))
 }
 function advance(from,dx,dz,random){
    let i=from.cell,s=from.along
    const theta=Math.atan2(dz,dx)
    if(from.initial&&Math.cos(edges[i].angle-theta)<0){
       s=edges[i].length-s;i=edges[i].reverse
    }
    s+=Math.hypot(dx,dz)
    let hops=0
    while(s>=edges[i].length){
       if(++hops>64)throw RangeError('Excessive hops')
       const old=edges[i]
       s-=old.length
       const opts=out.get(old.b)
       // A fork may be reached just before a turn. Retain competing directions.
       let total=0
       const cdf=opts.map(k=>{
          const angle=edges[k].angle
          total+=Math.exp(-.5*(wrap(angle-theta)/1.05)**2-.11*wrap(angle-old.angle)**2)
          return total
       })
       const u=random()*total
       i=opts[cdf.findIndex(v=>v>u)]
    }
    return pose(i,s)
 }
 function start(){
    let point=null,best=Infinity
    for(const [i,e] of edges.entries()){
       const x=origin[0]-e.x,z=origin[1]-e.z
       const m=Math.max(0,Math.min(e.length,x*e.ux+z*e.uz))
       const d=Math.hypot(x-e.ux*m,z-e.uz*m)
       if(d<best){best=d;point=pose(i,m,true)}
    }
    if(!point)throw Error('No edges')
    return point
 }
 return {start,advance,display}
}
