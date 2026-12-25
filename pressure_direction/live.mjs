// Portable inference for relative-pressure windows. No absolute pressure,
// identity or floor feature. The forest is retrained locally.
const finite=Number.isFinite
export function feature(v){
 if(v.length!==5||v.some(x=>!finite(x)||x<=0))return null
 const h=v.map(x=>-8434.5*Math.log(x/v[0]))
 const d=h.slice(1).map((x,i)=>x-h[i]),ordered=d.slice().sort((a,b)=>a-b)
 const mean=h[4]/4
 return [h[4],h[4]-h[2],h[2],Math.sqrt(d.reduce((s,x)=>s+(x-mean)**2,0)/4),
    d.reduce((s,x)=>s+Math.abs(x),0),Math.max(...h)-Math.min(...h),(ordered[1]+ordered[2])/2,
    h.reduce((a,b)=>a+b,0)/5,...d].map(Math.fround)
}
export function infer(model,seq){
 const x=feature(seq)
 if(!x)return null
 const probs=[0,0,0]
 if(model.width!==4||model.forest.length!==96)throw Error('Unknown forest')
 for(const tree of model.forest){
  let i=0,a=tree[0],depth=0
  while(a[0]>=0){
   if(++depth>8)throw Error('Invalid tree')
   i=x[a[0]]<=a[1]?a[2]:a[3]
   a=tree[i]
  }
  for(let j=0;j<3;j++)probs[j]+=a[4+j]
 }
 for(let j=0;j<3;j++)probs[j]/=model.forest.length
 const max=Math.max(...probs),direction=max>=model.minimum?probs.indexOf(max)-1:null
 return {probs,direction}
}

export class RelativePressure{
 constructor(model,origin,begin){
   this.origin=origin;this.start=begin;this.model=model
   this.last=-1;this.seq=[];this.ref=null
 }
 step(ms,sensorMs,p){
   if(!Number.isSafeInteger(ms)||ms<this.start||ms<=this.last)throw Error('Invalid pressure clock')
   const ok=Number.isSafeInteger(sensorMs)&&sensorMs>this.last&&sensorMs<=ms&&ms-sensorMs<=500&&finite(p)&&p>0
   if(!ok||this.last>=0&&ms!==this.last+500)this.seq=[]
   this.last=ms
   if(!ok)return null
   if(ms===this.start)this.ref=p
   if(this.ref===null)return null
   this.seq.push(p)
   if(this.seq.length>5)this.seq.shift()
   const shifted=this.seq.map(x=>this.origin-8434.5*Math.log(x/this.ref))
   const w=shifted.slice(-3).sort((a,b)=>a-b)
   const y=w.length===3?w[1]:shifted.at(-1)
   const r=this.model&&infer(this.model,this.seq)
   return {y,trend:r?.direction??0}
 }
}
