// A higher resolution *test movement*, never a shortcut for inference.
// Replay every flat segment; when it failed at the old stepping, require
// sub-mm agreement and a real supporting floor cell at each internal point.
export function dense(probe,grid){
  return (origin,points)=>{
    const old=probe(origin,points)
    if(old)return old
    const steps=[],owners=[],indexes=[]
    let a=origin.point
    for(const [i,b] of points.entries()){
      const n=Math.max(1,Math.ceil(Math.hypot(b[0]-a[0],b[2]-a[2])/.04))
      if(n>50)return null
      for(let j=1;j<=n;j++){
        steps.push(b.map((x,k)=>x*(j/n)+a[k]*((n-j)/n)))
        owners.push(i)
      }
      indexes.push(steps.length-1)
      a=b
    }
    const result=probe(origin,steps)
    if(!result||result.points.length!==steps.length)return null
    for(const [i,p] of result.points.entries()){
      const q=steps[i]
      const index=grid.nearest(p,.34)
      if(index<0||Math.abs(q[1]-p[1])>.3||Math.hypot(q[0]-p[0],q[2]-p[2])>.001)return null
      const x=grid.xyz(index)
      if(Math.abs(x[1]-p[1])>.3||Math.hypot(x[0]-p[0],x[2]-p[2])>grid.pitch/Math.sqrt(2)+.001)return null
    }
    return {...result,points:indexes.map(i=>result.points[i]),
       hits:result.hits.map(h=>({...h,index:owners[h.index]}))}
  }
}
