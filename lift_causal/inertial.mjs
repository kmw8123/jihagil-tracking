// Acceleration magnitude, bounded trailing hypotheses and a frozen binary forest.
// No files, permissions, timers, framework or network in the device code.
function check(ok) { if (!ok) throw new RangeError('Invalid lift input or weights') }
export async function readForest(buffer, sha) {
  check(buffer instanceof ArrayBuffer || buffer instanceof Uint8Array)
  const bytes=Uint8Array.from(new Uint8Array(buffer))
  check(bytes.byteLength>=820 && bytes.byteLength<2**24 && /^[0-9a-f]{64}$/.test(sha))
  const digest=await globalThis.crypto.subtle.digest('SHA-256',bytes)
  check(Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('')===sha)
  const view=new DataView(bytes.buffer)
  const word=i=>view.getUint32(4*i,true)
  const n=word(2), start=165
  check(word(0)===0x314C474A && word(1)===160 && word(3)===27 && n>=160 &&
        bytes.byteLength===start*4+n*12 && word(4)===0 && word(164)===n)
  const code=i=>word(start+i)
  const value=i=>view.getFloat64(4*(start+n)+8*i,true)
  for(let t=0;t<160;t++){
    const root=word(4+t),end=word(5+t),stack=[end]
    check(root<end && end<=n)
    for(let i=root;i<end;i++){
      const stop=stack.pop(),k=code(i)>>>24,right=code(i)&0xffffff
      check(i<stop && Number.isFinite(value(i)))
      if(k===27)check(right===0 && i+1===stop && value(i)>=0 && value(i)<=1)
      else{
        check(k<27 && right>i+1 && right<stop)
        stack.push(stop,right)
      }
    }
    check(stack.length===0)
  }
  return Object.freeze({predict(x){
    check(x.length===27 && x.every(Number.isFinite))
    let p=0
    for(let t=0;t<160;t++){
      let i=word(4+t)
      while(true){
        const k=code(i)>>>24
        if(k===27){p+=value(i);break}
        i=Math.fround(x[k])<=value(i)?i+1:code(i)&0xffffff
      }
    }
    return p/160
  }})
}


function summary(values) {
  if(!values.length)return null
  let sum=0,squares=0
  for(const v of values){sum+=v;squares+=v*v}
  const n=values.length, mean=sum/n
  values.sort((a,b)=>a-b)
  function q(f){
    const k=f*(n-1),lo=Math.floor(k),hi=Math.ceil(k)
    return (lo+1-k)*values[lo]+(k-lo)*values[hi]
  }
  return [q(.5),q(.9)-q(.1),mean,Math.sqrt(Math.max(0,squares/n-mean*mean))]
}


export class Magnitudes {
  constructor(){this.start=null;this.last=-1;this.tick=0;this.values=[]}
  push(row,emit) {
    check(row.length===4 && row.every(Number.isFinite) && row[0]>=0 && row[0]>=this.last)
    const [time,x,y,z]=row
    if(this.start===null)this.start=time
    const tick=Math.floor((time-this.start)*4)
    check(tick-this.tick<=345600 && this.values.length<10000)
    while(this.tick<tick){
      emit(time,summary(this.values))
      this.values=[]
      this.tick++
    }
    this.values.push(Math.sqrt(x*x+y*y+z*z))
    this.last=time
  }
}

const G=9.80665
export class Inertial {
  constructor(forest){
    this.forest=forest
    this.previous=null
    this.index=-1
    this.window=[]
    this.sums=[0,0,0,0,0]
  }
  update(bin) {
    const valid=bin!==null
    check(!valid || (bin.length===4 && bin.every(Number.isFinite) &&
      // Equal quantiles can differ by an ulp after interpolation.
      bin[0]>=0 && bin[1]>=-4*Number.EPSILON*Math.max(1,bin[0]) && bin[2]>=0 && bin[3]>=0))
    const [med,spread,mean,std]=bin??[0,0,0,0]
    const x=.65*med+.35*mean,r=x-G,noise=Math.min(std,5)
    const before=this.sums
    this.sums=[before[0]+r,before[1]+r*r,before[2]+noise,before[3]+Math.min(Math.abs(r),2),
               before[4]+Number(!valid)]
    const w=this.window
    w.push({med,spread,mean,x,noise,before})
    if(w.length>122)w.shift()
    this.index++
    const j=w.length-2
    if(j<8 || !valid)return null
    const B=w[j],C=w[j+1],Y=w[j-1],brake=(B.x+C.x)/2
    if(Math.abs(brake-G)>=2.5)return null
    let best=null
    for(let i=j-8;i>=0;i--){
      const A=w[i],D=w[i+1]
      if(A.before[4]!==this.sums[4])break
      const start=(A.x+D.x)/2,delta=start-brake
      if(Math.abs(delta)<=.24 || Math.abs(start-G)>=2.5)continue
      const mid=k=>(Y.before[k]-w[i+3].before[k])/(j-i-4)
      const grav=mid(0),d=Math.sign(delta),L=d*(start-G-grav),R=d*(G+grav-brake)
      const strength=Math.min(L,R)
      if(strength<=.08 || Math.abs(grav)>=.85)continue
      const quiet=mid(2),inner=Math.sqrt(Math.max(0,mid(1)-grav*grav))
      const symmetry=strength/(.05+Math.max(L,R))
      const peak=(A.noise+D.noise+B.noise+C.noise)/4
      const quality=Math.pow(strength,.6)*Math.sqrt(symmetry)*
           Math.exp(-2.5*quiet-1.1*peak-2*inner-.7*Math.abs(grav))
      if(best && quality<=best.quality)continue
      const g=G+grav,X=w[i+2],ln=(A.noise+D.noise)/2,rn=(B.noise+C.noise)/2
      const mass=.25*(A.x+D.x+X.x-3*g)*d,stop=.25*(3*g-(Y.x+B.x+C.x))*d
      const f=[L,R,strength,Math.max(L,R),symmetry,Math.abs(L-R),Math.abs(grav),
               quiet,inner,mid(3)-Math.abs(grav),ln,rn,Math.max(ln,rn),peak,
               (A.spread+D.spread+B.spread+C.spread)/4,Math.abs(A.x-D.x),Math.abs(B.x-C.x),
               d*(X.x-g),d*(g-Y.x),mass,stop,Math.abs(mass-stop),.5*(mass+stop),
               quality,(j-i)/4,Math.abs(A.med-A.mean)+Math.abs(B.med-B.mean),
               Math.abs(D.med-D.mean)+Math.abs(C.med-C.mean)]
      best={d,quality,f}
    }
    if(!best)return null
    const score=this.forest.predict(best.f)
    const alarm=score>=.75 && this.previous?.tick===this.index-1 &&
        this.previous.direction===best.d && this.previous.score>=.75
    this.previous={tick:this.index,direction:best.d,score,alarm}
    return {...this.previous}
  }
}
