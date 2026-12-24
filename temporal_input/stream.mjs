// Candidate coordinates and distances are in local horizontal metres.
// Raw scores are ranked stably before selecting the 13 alternatives.
import {COUNT,SPAN,CHANNELS,TemporalLive} from '../temporal_live/live.mjs'

const GRID=8, EPS=1e-8
const finite=Number.isFinite
const clip=x=>Math.min(12,x)/6
const signed=x=>Math.max(-10,Math.min(10,x))/5
const decay=Array.from({length:SPAN},(_,i)=>.93**i)
const peak=Array.from({length:SPAN},(_,i)=>.95**i)

function check(ok) {
  if(!ok) throw new RangeError('Invalid half-second tick or grid input')
}

function vector(v,n){
  check((Array.isArray(v)||ArrayBuffer.isView(v)) && v.length===n)
  for(let i=0;i<n;i++) check(typeof v[i]==='number' && (finite(v[i])||Number.isNaN(v[i])))
}

// Copy values once. Caller-owned coordinate buffers may be reused immediately.
function observed(tick,grid) {
  if(tick%2) {
    check(grid==null)
    return null
  }
  check(grid && grid.tick===tick && Array.isArray(grid.candidates) && grid.candidates.length<=GRID)
  const rows=[]
  for(let j=0;j<grid.candidates.length;j++){
    const row=grid.candidates[j]
    vector(row,3)
    if(row[2]>0 && row.every(finite)) rows.push({x:row[0],y:row[1],q:Math.min(1,row[2]),j})
  }
  return rows.sort((a,b)=>b.q-a.q || a.j-b.j)
}

function cloud(history,x,y,u,v,distance) {
  const size=SPAN*GRID
  const px=new Float64Array(size).fill(x)
  const py=new Float64Array(size).fill(y)
  const q=new Float64Array(size)
  const frames=[]
  for(let t=0;t<history.length;t++) {
    const s=history[t]
    const dx=u-s.u, dy=v-s.v
    for(let j=0;j<s.rows.length;j++){
      const r=s.rows[j], k=t*GRID+j
      px[k]=r.x+dx
      py[k]=r.y+dy
      q[k]=r.q
    }
    frames.push({dx,dy,px:s.x+dx,py:s.y+dy,path:distance-s.distance})
  }
  return {x,y,px,py,q,frames}
}

// Pairwise summation for the longer support window.
function sum(a,n) {
  if(n===4) return a[0]+a[1]+a[2]+a[3]
  const p=(a[0]+a[8])+(a[1]+a[9])
  const r=(a[2]+a[10])+(a[3]+a[11])
  const s=(a[4]+a[12])+(a[5]+a[13])
  const t=(a[6]+a[14])+(a[7]+a[15])
  return (p+r)+(s+t)
}

function centroid(px,py,q,n) {
  const weights=new Float64Array(n)
  const mass=new Float64Array(n)
  for(let i=0;i<n;i++) mass[i]=q[i*GRID]**2*decay[i]
  let best=0, x=0, y=0
  for(let i=0;i<n;i++){
    if(!mass[i]) continue
    const cx=px[i*GRID],cy=py[i*GRID]
    for(let j=0;j<n;j++) {
      const d=Math.hypot(cx-px[j*GRID],cy-py[j*GRID])
      weights[j]=mass[j]/(1+(d/3)**2)
    }
    const strength=sum(weights,n)
    if(strength>best){
      best=strength
      x=0; y=0
      for(let j=0;j<n;j++){
        x+=px[GRID*j]*weights[j]
        y+=py[GRID*j]*weights[j]
      }
    }
  }
  const d=Math.max(1e-9,best)
  return [x/d,y/d,best>0]
}

function choices({px,py,q,x,y}) {
  const loc=new Float64Array(2*COUNT)
  const valid=new Uint8Array(COUNT)
  let count=0
  function push(cx,cy,ok) {
    const dist=Math.hypot(cx-x,cy-y)
    loc[2*count]=cx
    loc[2*count+1]=cy
    valid[count++]=ok && dist>.35+EPS && dist<65-EPS ? 1 : 0
  }
  for(let i=0;i<GRID;i++) push(px[i],py[i],q[i]>0)
  for(const [lo,hi] of [[1,5],[5,10],[10,16]]){
    let j=lo*GRID, best=q[j]
    for(let k=lo+1;k<hi;k++){
      const value=q[k*GRID]*peak[k-lo]
      if(value>best){ best=value; j=k*GRID }
    }
    push(px[j],py[j],q[j]>0)
  }
  for(const n of [4,16]) push(...centroid(px,py,q,n))
  return {valid,loc}
}

function encode(h) {
  const {loc,valid}=choices(h)
  const {q,px,py,frames}=h
  const x=new Float32Array(COUNT*SPAN*CHANNELS)
  for(let t=0;t<frames.length;t++){
    const frame=frames[t]
    const start=t*GRID
    const top=q[start]
    const sx=frame.px-h.x, sy=frame.py-h.y
    let baseMatch,baseBroad,baseRival,basePeak,baseGap,basePast
    for(let k=-1;k<COUNT;k++){
      const cx=k<0 ? h.x : loc[2*k], cy=k<0 ? h.y : loc[2*k+1]
      let match=0, broad=0, rival=0, gap=65, nearest=65
      for(let j=start;j<start+GRID && q[j]>0;j++){
        const d=Math.hypot(px[j]-cx,py[j]-cy)
        match=Math.max(match,q[j]/(1+(d/2.5)**2))
        broad=Math.max(broad,q[j]/(1+(d/5)**2))
        if(d>5+EPS) rival=Math.max(rival,q[j])
        if(j===start) nearest=d
        gap=Math.min(gap,d)
      }
      const past=Math.hypot(cx-frame.px,cy-frame.py)
      if(k<0){
        baseMatch=match; baseBroad=broad; baseRival=rival
        basePeak=nearest; baseGap=gap; basePast=past
        continue
      }
      const sep=Math.hypot(cx-h.x,cy-h.y)
      const scale=Math.max(.10,sep)
      const ax=(cx-h.x)/scale, ay=(cy-h.y)/scale
      let i=(k*SPAN+t)*CHANNELS
      x[i++]=baseMatch; x[i++]=match
      x[i++]=baseBroad; x[i++]=broad
      x[i++]=baseRival; x[i++]=rival
      x[i++]=clip(basePeak); x[i++]=clip(nearest)
      x[i++]=clip(baseGap); x[i++]=clip(gap)
      x[i++]=clip(basePast); x[i++]=clip(past)
      x[i++]=match-baseMatch; x[i++]=broad-baseBroad
      x[i++]=top; x[i++]=top-q[start+1]
      x[i++]=clip(sep); x[i++]=Math.min(1,sep/30)
      x[i++]=signed(sx*ax+sy*ay); x[i++]=clip(Math.abs(sy*ax-sx*ay))
      x[i++]=signed(frame.dx*ax+frame.dy*ay)
      x[i++]=clip(Math.abs(frame.dy*ax-frame.dx*ay))
      x[i++]=clip(frame.path); x[i++]=clip(Math.hypot(frame.dx,frame.dy))
      x[i++]=top>0; x[i++]=gap<=3+EPS; x[i++]=baseGap<=3+EPS; x[i++]=1
    }
  }
  return {x,loc,valid}
}

export class GridInputs {
  #tick=0
  #level=NaN
  #good=false
  #history=[]
  #u=0
  #v=0
  #distance=0

  step({tick,base,delta,reference,grid}) {
    check(tick===this.#tick && Number.isSafeInteger(tick))
    vector(base,3)
    vector(delta,2)
    check(typeof reference==='number' && (finite(reference)||Number.isNaN(reference)))
    const rows=observed(tick,grid)
    const [x,y,floor]=base
    const good=base.every(finite) && delta.every(finite) && floor===reference
    if(!good || !this.#good || this.#level!==floor) this.#history.length=0
    this.#tick++
    this.#level=floor
    this.#good=good
    if(good) {
      this.#u+=delta[0]
      this.#v+=delta[1]
      this.#distance+=Math.hypot(delta[0],delta[1])
    }
    if(tick%2) return null
    if(good){
      this.#history.unshift({x,y,u:this.#u,v:this.#v,distance:this.#distance,rows})
      if(this.#history.length>SPAN) this.#history.pop()
    }
    // np.nan_to_num(x + 1j*y) also loses the real term when y is NaN.
    const cx=finite(x)&&finite(y) ? x : 0
    return encode(cloud(this.#history,cx,finite(y)?y:0,this.#u,this.#v,this.#distance))
  }
}

export class TemporalGrid {
  #input=new GridInputs()
  #display
  constructor(model) { this.#display=new TemporalLive(model) }
  step(frame) {
    const evidence=this.#input.step(frame)
    const value=this.#display.step({...frame,...evidence})
    return {...value,evidence}
  }
}
