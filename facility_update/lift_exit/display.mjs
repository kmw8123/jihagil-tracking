// Call on the current output only. Does not mutate, commit a new event,
// feed a location back to the tracker or assume any true transfer time.
export function displayFallback(path,q,excludeSource=true){
  if(!path.pending||!q?.best?.repair||q.n<3||q.best.returned||
     (excludeSource&&!q.decisive))return path
  const {point,e}=q.best
  return {...path,point:point.slice(),floor:e.a.floor,paid:e.a.paid,pending:false,provisional:true}
}
