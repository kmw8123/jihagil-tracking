// Shortest distances between continuous positions, using node identity, not proximity.
export function corridorDistance(rows) {
  const arcs = new Map()
  const edges = rows.map(([u,v,x,z,a,b])=>{
    const length = Math.hypot(a-x,b-z)
    if (!Number.isFinite(length) || length<=0 || u===v) throw Error('Invalid corridor')
    if (!arcs.has(u)) arcs.set(u,new Map())
    arcs.get(u).set(v,length)
    return {u,v,length}
  })
  for (const {u,v,length} of edges)
    if (Math.abs(length-(arcs.get(v)?.get(u)??Infinity))>1e-7) throw Error('Two-way graph required')
  const cache = new Map()
  function distances(start) {
    if (cache.has(start)) return cache.get(start)
    const d = new Map([[start,0]]), active = new Set([start])
    while(active.size){
      let best = Infinity, i
      for (const k of active) if (d.get(k)<best) {best=d.get(k);i=k}
      active.delete(i)
      for (const [j,len] of arcs.get(i)) {
        const cost = best+len
        if(cost<(d.get(j)??Infinity)){d.set(j,cost);active.add(j)}
      }
    }
    if (cache.size>=96) cache.delete(cache.keys().next().value)
    cache.set(start,d)
    return d
  }
  return (a,b)=>{
    const i=edges[a.cell], j=edges[b.cell], s=a.along, t=b.along
    if (!(i&&j&&s>=-1e-7&&t>=-1e-7&&s<=i.length+1e-7&&t<=j.length+1e-7)) throw Error('Edge range')
    if (a.cell===b.cell) return Math.abs(s-t)
    if (i.u===j.v && i.v===j.u) return Math.abs(i.length-t-s)
    const u=distances(i.u),v=distances(i.v)
    return Math.min(s+(u.get(j.u)??Infinity)+t,s+(u.get(j.v)??Infinity)+j.length-t,
      i.length-s+(v.get(j.u)??Infinity)+t,i.length-s+(v.get(j.v)??Infinity)+j.length-t)
  }
}

export function medoid(candidates,from,metric){
  if (!candidates.length) throw Error('No candidates')
  const sums = candidates.map(()=>0)
  let width=0
  for(let i=0;i<candidates.length;i++) for(let j=0;j<i;j++){
    const d=metric(candidates[i],candidates[j])
    if(!(d>=0 && Number.isFinite(d))) throw Error('Disconnected proposals')
    sums[i]+=d;sums[j]+=d;width=Math.max(width,d)
  }
  let score=Infinity, gap=Infinity, choice
  for (let i=0;i<sums.length;i++){
    const distance=metric(from,candidates[i])
    if(sums[i]<score-1e-8 || (Math.abs(sums[i]-score)<=1e-8&&distance<gap-1e-8)){
      choice=candidates[i];score=sums[i];gap=distance
    }
  }
  if (!choice) throw Error('No connected choice')
  return {choice,width}
}
