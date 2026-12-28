// Each physical navigator may edit its own field for wide turns or landing
// preferences. Cache only unmodified engine returns. Always provide a copy.
export function cached(g,limit=96*1024**2){
  const fields=new Map(),surface=Object.create(g)
  let used=0
  surface.field=(...args)=>{
    if(args.some(v=>typeof v!=='number'&&typeof v!=='boolean'))return g.field(...args)
    const k=args.map(v=>typeof v+'='+v).join('/')
    let result=fields.get(k)
    if(result)fields.delete(k)
    else{
      result=g.field(...args)
      if(result.byteLength>limit)return result
      while(used+result.byteLength>limit){
        const id=fields.keys().next().value
        used-=fields.get(id).byteLength;fields.delete(id)
      }
      used+=result.byteLength
    }
    fields.set(k,result)
    return result.slice()
  }
  return surface
}
