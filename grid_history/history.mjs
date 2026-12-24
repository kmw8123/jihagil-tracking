// Exact grid history for the normalized one-second input of field.profile.
const STEP=1.5, ORDER=2**20, LIMIT=12, f32=Math.fround
const decay=Array.from({length:LIMIT+1},(_,t)=>f32(.93**t))
function check(test){
  if(!test) throw new RangeError('Inconsistent floor or grid history input')
}
function validate(v,n){
  check((Array.isArray(v)||ArrayBuffer.isView(v)) && v.length===n)
  for(let i=0;i<n;i++) check(Number.isFinite(v[i]))
}
function even(x){
  const k=Math.floor(x)
  return x-k===.5 && k%2===0?k:Math.round(x)
}
function quantize(x){ return f32(even(x*1e5)/1e5) }

// Keep anonymous, per-floor channel columns contiguous. A scan touches only
// the active columns. Channels need the same local ordering as the survey.
function transpose(x,n){
  const width=x.length/n
  check(Number.isInteger(width))
  validate(x,n*width)
  const y=Array.from({length:width},()=>new Float64Array(n))
  for(let i=0;i<n;i++) for(let k=0;k<width;k++) y[k][i]=x[width*i+k]
  return y
}

function addSignal(sum,channels,obs,bias,scale){
  validate(obs,channels.length)
  const n=sum.length
  const dot=new Float64Array(n)
  let active=false
  for(let k=0;k<obs.length;k++){
    if(obs[k]===0) continue
    active=true
    const column=channels[k], v=obs[k]
    for(let i=0;i<n;i++) dot[i]+=v*column[i]
  }
  if(active) for(let i=0;i<n;i++) sum[i]+=(dot[i]-bias)*scale
  return active
}

export class SurveyFloor {
  #mag; #wifi; #ble; #norm
  #keys; #ok; #stencil=new Map(); #memo=new Map()
  constructor({bank,mag,wifi,ble,stencil}){
    const n=bank.length/4
    check(Number.isInteger(n) && n>0)
    validate(bank,n*4)
    validate(mag,3*n)
    this.#mag=Float64Array.from(mag)
    this.#norm=new Float64Array(n)
    this.#wifi=transpose(wifi,n)
    this.#ble=transpose(ble,n)
    this.#keys=new Float64Array(n)
    this.#ok=new Uint8Array(n)
    for(let i=0;i<n;i++){
      const a=mag[3*i], b=mag[3*i+1], c=mag[3*i+2]
      this.#norm[i]=a*a+b*b+c*c
      const x=bank[4*i]/STEP,y=bank[4*i+1]/STEP,flag=bank[4*i+3]
      check(Number.isInteger(x) && Number.isInteger(y) && Math.abs(x)<=ORDER/4 &&
        Math.abs(y)<=ORDER/4 && (flag===0 || flag===1))
      this.#keys[i]=x*ORDER+y
      this.#ok[i]=flag
    }
    validate(stencil,stencil.length)
    check(stencil.length%3===0)
    // Stencil is fixed offline by cKDTree. Preserve its nearest-neighbour ties.
    for(let i=0;i<stencil.length;i+=3){
      const key=stencil[i],ref=stencil[i+1],w=stencil[i+2]
      check(Number.isSafeInteger(key) && Number.isInteger(ref) && ref>=0 && ref<n &&
        w>0 && w<=1 && !this.#stencil.has(key))
      this.#stencil.set(key,[ref,f32(w)])
    }
    for(let i=0;i<n;i++){
      const p=this.#stencil.get(this.#keys[i])
      check(p && p[0]===i && p[1]===1)
    }
  }
  get n(){return this.#keys.length}

  likelihood({mag,ok,wifi,ble}){
    validate(mag,3)
    check(ok===0 || ok===1 || typeof ok==='boolean')
    const n=this.n
    const a=new Float32Array(n),r=new Float32Array(n),sum=new Float64Array(n)
    const w=addSignal(sum,this.#wifi,wifi,.45,5)
    const b=addSignal(sum,this.#ble,ble,.30,2.5)
    const fresh=Number(w||b)
    const [x,y,z]=mag
    const norm=x*x+y*y+z*z
    const m=this.#mag
    for(let i=0;i<n;i++){
      if(ok && this.#ok[i]){
        const dot=x*m[i*3]+y*m[i*3+1]+z*m[i*3+2]
        const d=Math.max(0,norm+this.#norm[i]-2*dot)
        a[i]=quantize((1/(1+d/80)-.42)*1.9)
      }
      if(fresh) r[i]=quantize(sum[i])
    }
    return {a,r,fresh,valid:!!(ok||fresh)}
  }

  accumulate(dx,dy,{a,r,valid},off,sm,sr,seen,short,prior){
    check(Number.isSafeInteger(dx) && Number.isSafeInteger(dy) &&
      Math.abs(dx)<=ORDER/4 && Math.abs(dy)<=ORDER/4)
    const shift=dx*ORDER+dy
    let links=this.#memo.get(shift)
    const n=this.n
    if(!links){
      const ref=new Int32Array(n), weight=new Float32Array(n)
      for(let i=0;i<n;i++){
        const link=this.#stencil.get(this.#keys[i]+shift)
        if(link){ref[i]=link[0]; weight[i]=link[1]}
      }
      if(this.#memo.size>=32) this.#memo.delete(this.#memo.keys().next().value)
      links={ref,weight}
      this.#memo.set(shift,links)
    }
    const {ref,weight}=links
    const target=off<=3?short:prior
    const d=decay[off]
    for(let i=0;i<n;i++){
      const w=weight[i]
      if(!w) continue
      const m=f32(a[ref[i]]*w), r1=f32(r[ref[i]]*w)
      if(valid) seen[i]+=w
      sm[i]+=f32(d*m)
      sr[i]+=f32(d*r1)
      target[i]+=f32(m+r1)
    }
  }
}

export class GridHistory {
  #next=0; #start=0; #floor; #history=[]; #arc=0
  step({tick,start,u,arc,floor,mag,ok,wifi,ble}){
    check(tick===this.#next && Number.isSafeInteger(tick) &&
      Number.isSafeInteger(start) && start>=this.#start && start<=tick/2 &&
      Number.isFinite(arc) && arc>=this.#arc)
    validate(u,2)
    const reset=this.#floor!==floor || this.#start!==start
    if(floor==null){
      this.#history=[]
      this.#floor=floor; this.#arc=arc; this.#start=start; this.#next+=2
      return null
    }
    check(floor instanceof SurveyFloor)
    const current={...floor.likelihood({mag,ok,wifi,ble}),x:u[0],y:u[1],arc}
    const history=reset?[current]:[current,...this.#history.slice(0,LIMIT)]
    const n=floor.n
    const score=new Float64Array(n)
    const fields=Array.from({length:5},()=>new Float32Array(n))
    const [sm,sr,seen]=fields
    let age=0,strength=0,length=0,packets=0
    for(let j=0;j<history.length;j++){
      const v=history[j]
      if(arc-v.arc>20) break
      const dx=even((v.x-current.x)/STEP), dy=even((v.y-current.y)/STEP)
      floor.accumulate(dx,dy,v,j,...fields)
      age++
      strength+=Number(v.valid)
      length=arc-v.arc
      packets+=v.fresh
    }
    for(let i=0;i<n;i++) score[i]=f32(sm[i]+sr[i])-.2*(strength-seen[i])
    this.#history=history; this.#floor=floor
    this.#arc=arc; this.#start=start; this.#next+=2
    return {mats:[score,...fields,current.a.slice(),current.r.slice()],
            aux:[age,strength,length,packets,current.fresh]}
  }
}
