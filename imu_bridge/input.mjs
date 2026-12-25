// Device-local IMU, synchronized elapsed seconds. Gravity is a separately
// reported vector, not computed from future samples. The local map uses +z down.
const valid=x=>Number.isFinite(x)
const norm=(x,y,z)=>Math.sqrt(x*x+y*y+z*z)
const kernels=Array.from({length:67},(_,k)=>{
 const c=new Float64Array(160),s=c.slice()
 for(let i=0;i<160;i++){
  const phase=2*Math.PI*i*(k+3)/400
  const w=.5-.5*Math.cos(2*Math.PI*i/159)
  c[i]=w*Math.cos(phase);s[i]=w*Math.sin(phase)
 }
 return [c,s]
})
function validate(rows,previous,now){
 if(!Array.isArray(rows))throw new TypeError("Sensor batch must be an array")
 let last=previous
 for(const row of rows){
   if(!(Array.isArray(row)||ArrayBuffer.isView(row))||row.length!==4||
      !row.every(valid)||row[0]<=previous||row[0]<last||row[0]>now||
      row[0]<0)throw new RangeError("Invalid or late sensor sample")
   last=row[0]
 }
}
function sample(rows,t,v){
 const prev=rows.at(-1)?.v??v
 rows.push({t,v,d:Math.abs(v-prev),cross:+(v*prev<0)})
}
function moments(rows,t,width){
 let n=0,abs=0,v=0,sq=0,d=0,c=0
 for(let i=rows.length-1;i>=0&&rows[i].t>t-width;i--){
   const w=rows[i]
   n++;abs+=Math.abs(w.v);v+=w.v;sq+=w.v*w.v;d+=w.d;c+=w.cross
 }
 n=Math.max(1,n)
 return [Math.min(5,abs/n),Math.sqrt(Math.max(0,sq/n-(v/n)**2)),d/n,c/n]
}
function cadence(a,t){
 const v=new Float64Array(160),mask=new Uint8Array(160)
 let n=0,sum=0,j=-1
 for(let i=0;i<160;i++){
   const now=t+(i-159)/40
   while(j+1<a.length&&a[j+1].t<=now)j++
   if(j>=0&&now-a[j].t<.10){
     mask[i]=1;v[i]=a[j].v;sum+=v[i];n++
   }
 }
 n=Math.max(1,n)
 let sq=0,ab=0,recent=0
 for(let i=0;i<160;i++){
   if(mask[i])v[i]-=sum/n
   sq+=v[i]*v[i]
   ab+=Math.abs(v[i]);if(i>=140)recent+=Math.abs(v[i])
 }
 let energy=0,peak=-1,frequency=0
 for(let k=0;k<kernels.length;k++){
   const [c,s]=kernels[k]
   let x=0,y=0
   for(let i=0;i<160;i++){x+=c[i]*v[i];y+=s[i]*v[i]}
   const e=x*x+y*y
   energy+=e
   if(k>=9&&k<=23&&e>peak){peak=e;frequency=(k+3)/10}
 }
 v.sort()
 const q=p=>{const f=159*p,i=Math.floor(f);return v[i]+(v[i+1]-v[i])*(f-i)}
 return [Math.sqrt(sq/n),q(.95)-q(.05),q(.75)-q(.25),frequency,peak/Math.max(.01,energy),n/160,recent/20,ab/160]
}

export class InputStream {
 constructor(heading){
   if(!valid(heading))throw new RangeError("Known starting direction required")
   this.k=0;this.a=[];this.g=[];this.u=null;this.heading=heading;this.usable=false
 }
 // Each stream can have a different sampling rate. Submit only samples
 // received by the given tick, in timestamp order within each stream.
 step({seconds,accel=[],gyro=[],gravity=[]}){
   const previous=this.k?this.k*.25:-1
   if(seconds!==(this.k+1)*.25)throw new RangeError("Expected next 250 ms tick")
   for(const rows of [accel,gyro,gravity])validate(rows,previous,seconds)
   for(const [t,x,y,z] of accel)sample(this.a,t,norm(x,y,z)-9.81)
   let j=0
   for(const [t,x,y,z] of gyro){
     while(j<gravity.length&&gravity[j][0]<=t)this.u=Array.from(gravity[j++])
     const dt=t-(this.g.at(-1)?.t??t)
     this.usable=!!this.u&&t-this.u[0]<.2
     if(this.usable&&dt<=.10){
       const [,a,b,c]=this.u
       this.heading-=dt*(a*x+b*y+c*z)/Math.max(.1,norm(a,b,c))
     }
     sample(this.g,t,norm(x,y,z))
   }
   if(j<gravity.length)this.u=Array.from(gravity.at(-1))
   this.k++
   const ok=this.usable&&seconds-this.g.at(-1)?.t<.2&&seconds-this.a.at(-1)?.t<.2
   // Retain at most the trailing 4.1 s, plus a previous sample to define
   // the first difference when there has been a long reception gap.
   const clip=(q,span)=>{
     let first=0
     while(first+1<q.length&&q[first].t<seconds-span)first++
     if(first)q.splice(0,first)
   }
   clip(this.a,4.1);clip(this.g,1.55)
   const x=[]
   for(const stream of [this.a,this.g])for(const width of [.5,1.5])x.push(...moments(stream,seconds,width))
   x.push(...cadence(this.a,seconds))
   return {x,ok,heading:ok?this.heading:null}
 }
}
