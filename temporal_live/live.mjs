// Inference from precomputed candidate evidence only. No map or sensor access.
export const COUNT=13, SPAN=16, CHANNELS=28
const SIZE=SPAN*CHANNELS
const widths=[[56,16],[32,16],[32,16],[32,24],[24,3]]
const check = ok => { if (!ok) throw new RangeError('Invalid time model or frame') }
const finite = Number.isFinite

function layer(pair, input, output) {
  const [w,b]=pair
  check(pair.length===2 && w.length===input && b.length===output)
  const weights=new Float32Array(input*output), bias=Float32Array.from(b)
  for(let i=0;i<input;i++){
    check(w[i].length===output && w[i].every(finite))
    for(let j=0;j<output;j++) weights[j*input+i]=w[i][j]
  }
  check(b.every(finite) && weights.every(finite) && bias.every(finite))
  return {input,output,weights,bias}
}

function evaluate(x,offset,layer,out,n,hidden) {
  const {input,output,weights,bias}=layer
  let at=0
  for(let i=offset;i<offset+n;i+=input) {
    for(let j=0;j<output;j++) {
      let a=0
      const start=j*input
      for(let k=0;k<input;k++) a=Math.fround(a+x[i+k]*weights[start+k])
      const u=Math.fround(a+bias[j])
      out[at++]=hidden ? Math.tanh(u) : u
    }
  }
  return at
}

export class TimeModel {
  #layers
  #a=new Float32Array(128)
  #b=new Float32Array(128)
  constructor(doc) {
    check(doc.kind==='time' && doc.model.length===widths.length)
    this.#layers=doc.model.map((p,j)=>layer(p,...widths[j]))
  }

  // x is float32 in candidate, newest-to-oldest, feature order.
  select(x,valid,loc) {
    check(x instanceof Float32Array && x.length===COUNT*SIZE &&
          valid.length===COUNT && loc.length===2*COUNT)
    const outputs=new Float32Array(COUNT*3)
    let index=0
    for(let k=0;k<COUNT;k++) {
      check(valid[k]===0 || valid[k]===1 || typeof valid[k]==='boolean')
      if(!valid[k]) { outputs[k*3]=-2; continue }
      const at=k*SIZE
      for(let i=at;i<at+SIZE;i++) check(finite(x[i]))
      let n=evaluate(x,at,this.#layers[0],this.#a,SIZE,true)
      n=evaluate(this.#a,0,this.#layers[1],this.#b,n,true)
      n=evaluate(this.#b,0,this.#layers[2],this.#a,n,true)
      n=evaluate(this.#a,0,this.#layers[3],this.#b,n,true)
      evaluate(this.#b,0,this.#layers[4],this.#a,n,false)
      for(let i=0;i<3;i++) outputs[3*k+i]=this.#a[i]
    }
    for(let i=1;i<COUNT;i++) if(outputs[3*i]>outputs[3*index]) index=i
    return {index,gain:outputs[3*index],point:[loc[2*index],loc[2*index+1]],outputs}
  }
}

const plus=([a,b],[c,d])=>[a+c,b+d]
const minus=([a,b],[c,d])=>[a-c,b-d]
const times=([a,b],k)=>[a*k,b*k]
const norm=([a,b])=>Math.hypot(a,b)
const cap=(u,r)=>times(u,Math.min(1,r/Math.max(norm(u),1e-8)))

export class Cautious {
  #next=0
  #good=false
  #floor
  #motion=[0,0]
  #recent=[]
  #goal=null
  #hold=-1
  #offset=[0,0]
  #position=null
  #last=-1

  step({tick,base,delta,reference},decision) {
    check(tick===this.#next && base.length===3 && delta.length===2)
    if(tick%2===0) check(decision && finite(decision.gain) && decision.point.length===2)
    else check(decision==null)
    const ready=finite(base[0]) && finite(base[1]) && finite(base[2])
    const good=ready && finite(delta[0]) && finite(delta[1]) && base[2]===reference
    if(!good || !this.#good || this.#floor!==base[2]){
      this.#recent.length=0
      this.#hold=-1
      this.#goal=null
      this.#offset=[0,0]
    }
    this.#next++
    this.#good=good
    this.#floor=base[2]
    if(good) this.#motion=plus(this.#motion,delta)
    if(!ready) return {position:Array.from(base),active:false}
    if(good && tick%2===0){
      const {gain,point}=decision
      const vote=gain>.30 && finite(point[0]) && finite(point[1]) ? minus(point,this.#motion) : null
      this.#recent.push(vote)
      if(this.#recent.length>4) this.#recent.shift()
      if(vote){
        let n=0,x=0,y=0
        for(const a of this.#recent) if(a && norm(minus(a,vote))<=3) {
          x+=a[0]; y+=a[1]; n++
        }
        if(n>=3){
          this.#goal=[.5*(vote[0]+x/n),.5*(vote[1]+y/n)]
          this.#hold=tick+4
        }
      }
    }
    const active=this.#goal!==null && tick<=this.#hold
    const wanted=active ? times(cap(minus(plus(this.#goal,this.#motion),base),8),.7) : [0,0]
    this.#offset=plus(this.#offset,cap(times(minus(wanted,this.#offset),.54),.85))
    if(!wanted[0] && !wanted[1] && norm(this.#offset)<.01) this.#offset=[0,0]
    if(this.#position===null) this.#position=[base[0],base[1]]
    else this.#position=plus(this.#position,cap(minus(plus(base,this.#offset),this.#position),1.5*(tick-this.#last)))
    this.#last=tick
    return {position:[...this.#position,base[2]],active}
  }
}

export class TemporalLive {
  #model
  #screen=new Cautious()
  constructor(model) { this.#model=model instanceof TimeModel ? model : new TimeModel(model) }
  step(frame) {
    const decision=frame.tick%2===0 ? this.#model.select(frame.x,frame.valid,frame.loc) : null
    return {...this.#screen.step(frame,decision),decision}
  }
}
