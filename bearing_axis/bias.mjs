// Input vectors must be local horizontal displacements, not headings from a destination.
const rad=Math.PI/180
export function buildingAxis(vectors){
 let x=0,y=0,s=0,count=0
 for(const [a,b] of vectors){
   const d=Math.hypot(a,b)
   if(!Number.isFinite(d)||d<.1)continue
   const theta=4*Math.atan2(b,a),w=Math.min(4,d)
   x+=w*Math.cos(theta);y+=w*Math.sin(theta);s+=w;count++
 }
 return {angle:Math.atan2(y,x)/4,concentration:s?Math.hypot(x,y)/s:0,count}
}
export function rotate(dx,dz,angle){
 const c=Math.cos(angle),s=Math.sin(angle)
 return [c*dx-s*dz,s*dx+c*dz]
}
export class HeadingBias {
 constructor(axis){
   if(!axis||!Number.isFinite(axis.angle)||!Number.isFinite(axis.concentration))throw RangeError('Axis')
   this.axis=axis
   this.enabled=axis.count>=2&&axis.concentration>=.5
   this.scores=new Float64Array(25)
   this.sums=new Float64Array(25)
   this.tail=[];this.length=0;this.mass=0;this.bias=0;this.reliable=false
   this.last=-Infinity
 }
 reset(){
   this.tail=[];this.length=0
   this.scores.fill(0);this.sums.fill(0);this.mass=0;this.bias=0;this.reliable=false
 }
 push(ms,dx,dz){
   if(!Number.isFinite(ms)||ms<0||ms<=this.last)throw RangeError('Clock')
   if(ms-this.last>750)this.reset()
   this.last=ms
   if(!Number.isFinite(dx)||!Number.isFinite(dz)){
     this.reset();return null
   }
   const d=Math.hypot(dx,dz)
   if(!this.enabled||d<1e-7)return [dx,dz]
   this.tail.push([dx,dz,d]);this.length+=d
   while(this.tail.length>1 && this.length-this.tail[0][2]>=2)this.length-=this.tail.shift()[2]
   let x=0,z=0
   for(const v of this.tail){x+=v[0];z+=v[1]}
   const a=Math.atan2(z,x)-this.axis.angle
   const heading=Math.atan2(Math.sin(4*a),Math.cos(4*a))/(4*rad)
   const accept=this.length>=1.2&&Math.hypot(x,z)>=.985*this.length&&Math.abs(heading)<=12
   const fade=Math.exp(-d/10)
   this.mass=this.mass*fade+(accept?d:0)
   let best=12
   for(let j=0;j<25;j++){
     const w=accept?d*Math.exp(-.5*((heading-(j-12))/1.75)**2):0
     this.scores[j]=fade*this.scores[j]+w
     this.sums[j]=fade*this.sums[j]+w*heading
     if(this.scores[j]>this.scores[best])best=j
   }
   this.reliable=this.scores[best]>=.90&&this.scores[best]>=.33*this.mass
   if(this.reliable){
     let sum=0,weight=0
     for(let k=Math.max(best-1,0);k<=Math.min(best+1,24);k++){
       sum+=this.sums[k];weight+=this.scores[k]
     }
     this.bias=sum/weight
   }else this.bias=0
   return rotate(dx,dz,-rad*this.bias)
 }
}
