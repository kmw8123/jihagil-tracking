// Optional second hypothesis. Use only earlier and current measurements.
// A rising pressure trend alone can neither advance nor start the walker.
export function calibrate(c,e,h,delta){
  const {x,z}=c.path[0]
  const forward=x*delta[0]+z*delta[1]
  const s=c.calibration
  s.raw+=forward
  const mid=s.raw-forward*.5
  const fraction=h/Math.abs(c.dy)
  if(e.walking===true&&e.direction===c.sign&&h>=1.5&&fraction>=.25&&fraction<=.8&&
      forward>0&&mid>1){
    const ratio=c.run*fraction/mid
    if(ratio>=2/3&&ratio<=1){
      if(s.previous!==null&&Math.abs(s.previous-ratio)<=.10){
        s.factor=.5*(s.previous+ratio)
      }
      s.previous=ratio
    }else s.previous=null
  }
  // Never fast-forward to make up a previous reduction. Keep all reverse and
  // lateral movement. Keep still while the raw path catches up with the fit.
  const accepted=forward>0?Math.max(0,Math.min(forward,s.factor*s.raw-s.used)):forward
  s.used+=accepted
  const removed=forward-accepted
  return [delta[0]-x*removed,delta[1]-z*removed]
}
