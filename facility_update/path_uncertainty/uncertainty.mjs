export function along(edge,length,angle,sd){
  if(edge.kind!=='walk')return length
  // E[cos(noise)] = exp(-sigma^2/2) for centred Gaussian heading noise.
  return length*Math.max(0,Math.cos(angle)*Math.exp(.5*sd*sd))
}
const decay=Math.exp(-.5/2)
export function nextVariance(previous,d,sd){
  const sig=d*sd
  const cross=(previous?.cross??0)*decay
  return {cross:cross+sig,variance:(previous?.variance??0)+sig*sig+2*cross*sig}
}
export function margin(q){
  return Math.max(1,2.5*Math.sqrt(q.uncertainty.variance))
}
