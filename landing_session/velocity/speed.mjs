// Correction of the causal half-second delta. No access to ground truth or map.
function median(values){
  const sorted=values.slice().sort((a,b)=>a-b)
  return (sorted[(sorted.length-1)>>1]+sorted[sorted.length>>1])*.5
}
const clamp=x=>Math.max(0,Math.min(1,x))
export class SlopeMotion {
  constructor(sensor,weights){
    if(typeof sensor?.step!=='function'||weights?.version!==1||
      !Array.isArray(weights.reduce)||weights.reduce.length!==2||
      !weights.reduce.every(x=>Number.isFinite(x)&&x>=0&&x<=.65))throw RangeError('Bad velocity model')
    this.sensor=sensor;this.coef=weights.reduce.slice()
    this.n=0;this.recent=[];this.bin=[]
    this.features=[0,0]
  }
  step(batch){
    if(batch.seconds!==(this.n+1)*.25)throw RangeError('Expected next quarter second')
    const q=this.sensor.step(batch)
    this.n++
    for(const [t,p] of batch.pressure??[]){
      if(!Number.isFinite(t)||t>batch.seconds||!Number.isFinite(p)||p<250||p>1150)
        throw RangeError('Invalid pressure observation')
      this.bin.push(p)
    }
    if(!q)return null
    this.features=[0,0]
    const h=this.bin.length?median(this.bin):null
    this.bin=[]
    if(!h||q.motion==='missing'){this.recent=[];return q}
    this.recent.push(h)
    if(this.recent.length>5)this.recent.shift()
    if(this.recent.length!==5||q.motion!=='moving')return q
    const a=8434.5*Math.log(this.recent[2]/h),b=4217.25*Math.log(this.recent[0]/h)
    const weight=a*b>0?clamp((Math.min(Math.abs(a),Math.abs(b))-.08)/.12):0
    if(weight===0)return q
    const fast=clamp(Math.hypot(...q.delta)*2-.5)
    this.features=[weight*(1-fast),weight*fast]
    const scale=1-this.features[0]*this.coef[0]-this.features[1]*this.coef[1]
    return {...q,delta:q.delta.map(v=>v*scale)}
  }
}
