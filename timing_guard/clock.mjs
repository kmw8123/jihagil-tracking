// Per-walk alignment. All timestamps are monotonic seconds on one clock.
const channels = ['ACCE', 'GYRO', 'PRES', 'GNSS', 'AHRS', 'MAGN']
const grid = (n, fn) => Array.from({ length: n }, (_,i) => fn(n-1-i))
const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
function unit(x) {
  const length = Math.hypot(...x)
  return x.map(v => v / Math.max(length, 1e-6))
}

function latest(q, at, ttl) {
  let lo=0, hi=q.length
  while (lo<hi) {
    const m=(lo+hi)>>1
    if (q[m].t<=at) lo=m+1
    else hi=m
  }
  const p=q[lo-1]
  return p && at-p.t<=ttl ? p.x.slice() : null
}

function magnetic(q, t) {
  const g=[0,0,0], fields=[]
  for (let j=9; j>=0; j--) {
    const a=latest(q.ACCE,t-j/20,.20), b=latest(q.MAGN,t-j/20,.25)
    if (!a || !b) continue
    for (let i=0;i<3;i++) g[i]+=a[i]
    const n=Math.hypot(...b)
    if (n>3 && n<300) fields.push(b)
  }
  if (fields.length<5 || Math.hypot(...g)<=25) return null
  const up=unit(g), sums=[0,0,0]
  for (const b of fields) {
    const n=Math.hypot(...b), v=dot(b,up)
    const values=[n,v,Math.sqrt(Math.max(0,n*n-v*v))]
    values.forEach((x,i) => { sums[i]+=Math.min(150,Math.max(-150,x)) })
  }
  return sums.map(x=>x/fields.length)
}

export class SensorClock {
  #q=Object.fromEntries(channels.map(k=>[k,[]]))
  #sealed=-Infinity
  #start
  #index=0
  #received=-Infinity
  late=0

  constructor(start) {
    if (!Number.isFinite(start)) throw new TypeError('Invalid starting time')
    this.#start=start
  }

  // Submit events in callback order, then close each tick. Equal times are allowed.
  accept(kind,t,received,values) {
    if (!channels.includes(kind) || !Number.isFinite(t) || !Number.isFinite(received)
        || t>received || received<this.#received || !Array.isArray(values)
        || values.length!==(kind==='PRES'?1:3) || !values.every(Number.isFinite)
        || (kind==='PRES' && values[0]<=0)
        || (kind==='GNSS' && (values[2]<=0 || Math.abs(values[0])>90 || Math.abs(values[1])>180)))
      throw new TypeError('Invalid sensor packet or clock')
    if (received>this.next) throw new RangeError('Close elapsed ticks before accepting this packet')
    this.#received=received
    if (t<=this.#sealed) {this.late++; return false}
    if (t<this.#start-3.5) return false
    const q=this.#q[kind]
    let i=q.length
    while (i && q[i-1].t>t) i--
    q.splice(i,0,{t,x:values.slice()})
    return true
  }

  // Recorder timestamps are nanoseconds relative to recording start. Pressure is Pa.
  android(kind,t_ns,recv_ns,values) {
    if (!Number.isSafeInteger(t_ns) || !Number.isSafeInteger(recv_ns)
        || t_ns<0 || recv_ns<0 || !Array.isArray(values))
      throw new TypeError('Invalid Android reading')
    return this.accept(kind,t_ns/1e9,recv_ns/1e9,kind==='PRES'?values.map(v=>v/100):values)
  }

  get next() {return this.#start+.5*this.#index}

  close(now) {
    const t=this.next
    if (!Number.isFinite(now) || now<t) throw new RangeError('Tick not reached')
    const first=this.#index===0, q=this.#q
    const imu=grid(first?75:25,j=>[
      latest(q.ACCE,t-j/50,.16),latest(q.GYRO,t-j/50,.16)])
    const valid=!first && imu.filter(([a,g])=>a && g).length>=18
    const ahrs=first?[]:grid(25,j=>latest(q.AHRS,t-j*.02,.16))
    const p=grid(12,j=>latest(q.PRES,t-j*.2,1.2)).filter(Boolean).map(x=>x[0]).sort((a,b)=>a-b)
    const pressure=p.length?(p[(p.length-1)>>1]+p[p.length>>1])/2:null
    let gps=null
    if (!first) for (const e of q.GNSS) {
      if (e.t>this.#sealed && (!gps || e.x[2]<=gps[2])) gps=e.x.slice()
    }
    const mag=first?null:magnetic(q,t)
    this.#sealed=t
    this.#index++
    for (const k of channels) this.#q[k]=q[k].filter(e=>e.t>=t-(k==='PRES'?3.5:.8))
    return {t,first,imu,valid,ahrs,pressure,gps,mag}
  }
}
