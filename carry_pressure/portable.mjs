// A single completed activity, with the same feature order as vertical_modes/prepare.py.
// No filesystem, platform sensors, network, IDs, GPS, clock or external dependencies.
export const labels = Object.freeze(['Other','Upstairs','Downstairs','ElevatorUp','ElevatorDown','Unknown'])

function check(value) {
  if (!value) throw new RangeError('Invalid activity inputs or model')
}

function mean(x) { return x.reduce((a,b)=>a+b,0)/x.length }
function std(x) {
  const m = mean(x)
  return Math.sqrt(x.reduce((a,b)=>a+(b-m)*(b-m),0)/x.length)
}

function quantiles(x, fractions) {
  const fixed = [...x].sort((a,b)=>a-b)
  return fractions.map(p=>{
    const i = p*(x.length-1), first = Math.floor(i), w = i-first
    const a=fixed[first], b=fixed[Math.ceil(i)]
    return w<.5 ? a+(b-a)*w : b-(b-a)*(1-w)
  })
}

function valid(rows,width) {
  check(Array.isArray(rows))
  for (let i=0;i<rows.length;++i) {
    const row = rows[i]
    check(row.length===width && (i===0 || rows[i-1][0]<=row[0]))
    for (const value of row) check(Number.isFinite(value))
  }
}

function motion(rows) {
  valid(rows,4)
  if (rows.length<8) return Array(12).fill(0)
  const sizes = rows.map(([,x,y,z])=>Math.sqrt(x*x+y*y+z*z))
  const q=quantiles(sizes,[.05,.25,.5,.75,.95])
  const jerk=sizes.slice(1).map((s,i)=>Math.abs(s-sizes[i])/Math.max(.0001,rows[i+1][0]-rows[i][0]))
  const diff=sizes.map(s=>Math.abs(s-q[2]))
  return [1,std(sizes),...q,mean(diff),...quantiles(jerk,[.25,.5,.9]),diff.filter(v=>v>.5).length/sizes.length]
}

function pressure(rows) {
  valid(rows,2)
  const p=rows.filter(([,v])=>v>0)
  if (p.length<8 || p.at(-1)[0]-p[0][0]<=1) return Array(12).fill(0)
  const central=quantiles(p.map(r=>r[1]),[.5])[0], bins=[], times=[]
  for (const [t,v] of p) {
    const second=Math.floor(t-p[0][0])
    if (second!==times.at(-1)) { bins.push([]); times.push(second) }
    bins.at(-1).push(-8434.5*Math.log(v/central))
  }
  const z=bins.map(b=>quantiles(b,[.5])[0])
  const change=z.at(-1)-z[0], duration=p.at(-1)[0]-p[0][0]
  const rate=z.slice(1).map((v,i)=>(v-z[i])/(times[i+1]-times[i]))
  const total=z.slice(1).reduce((sum,v,i)=>sum+Math.abs(v-z[i]),0)
  const span=z.reduce((a,b)=>Math.max(a,b))-z.reduce((a,b)=>Math.min(a,b))
  return [1,change,Math.abs(change),span,change/duration,std(rate),...quantiles(rate,[.05,.5,.95]),
          rate.filter(r=>r>.1).length/rate.length,rate.filter(r=>r<-.1).length/rate.length,
          change/(total+.01)]
}

// Absolute or relative non-decreasing seconds. Keep accelerometer gravity.
export function features(accelerometer,gyroscope=[],barometer=[]) {
  const x=[...motion(accelerometer),...motion(gyroscope),...pressure(barometer)]
  check(x.every(Number.isFinite))
  return x
}

function parse(bytes) {
  const d=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength)
  const u=i=>d.getUint32(i*4,true)
  const trees=u(2), nodes=u(3), leaves=u(4), count=u(5)
  check(u(0)===0x3150474a && u(1)===1 && trees===128 && u(6)===36 && u(7)===5)
  const start=8+trees, border=(start+nodes)*4, output=border+nodes*8
  check(leaves>0 && nodes===2*leaves-trees && nodes>=trees && count>0 && count<=leaves &&
        bytes.byteLength===output+40*count && u(8)===0)
  const code=i=>u(start+i)
  const bound=i=>d.getFloat64(border+8*i,true)
  const value=(i,c)=>d.getFloat64(output+40*i+8*c,true)
  for(let i=0;i<count;i++){
    let total=0
    for(let c=0;c<5;c++){
      const prob=value(i,c)
      check(prob>=0 && prob<=1)
      total+=prob
    }
    check(Math.abs(total-1)<1e-10)
  }
  for(let t=0;t<trees;t++){
    const first=u(8+t), limit=t+1<trees ? u(9+t) : nodes
    check(first<limit && limit<=nodes)
    const ends=[limit]
    for(let i=first;i<limit;i++){
      const end=ends.pop(), word=code(i), k=word>>>24, ptr=word&0xffffff
      check(i<end)
      if (k===36) {
        check(ptr<count && end===i+1 && bound(i)===0)
      } else {
        check(k<36 && ptr>i+1 && ptr<end && Number.isFinite(bound(i)))
        ends.push(end,ptr)
      }
    }
    check(ends.length===0)
  }
  return Object.freeze({
    predict(x){
      check(x.length===36)
      for (const v of x) check(Number.isFinite(v) && Number.isFinite(Math.fround(v)))
      for (const i of [0,12,24]) {
        check(x[i]===0 || x[i]===1)
        if(x[i]===0) for(let j=1;j<12;j++) check(x[i+j]===0)
      }
      const scores=[0,0,0,0,0]
      for(let t=0;t<trees;t++){
        let i=u(8+t)
        while(true){
          const word=code(i), k=word>>>24, ptr=word&0xffffff
          if(k===36){
            for(let c=0;c<5;c++) scores[c]+=value(ptr,c)
            break
          }
          i=Math.fround(x[k])<=bound(i) ? i+1 : ptr
        }
      }
      for(let c=0;c<5;c++) scores[c]/=trees
      const id=x[0] ? scores.indexOf(Math.max(...scores)) : 5
      return {id, label:labels[id], probabilities:scores}
    }
  })
}

export async function loadWeights(input,sha256) {
  check(input instanceof ArrayBuffer || input instanceof Uint8Array)
  check(input.byteLength>=544 && input.byteLength<=16777216 &&
        typeof sha256==='string' && /^[0-9a-f]{64}$/.test(sha256))
  const bytes=input instanceof ArrayBuffer ? new Uint8Array(input.slice(0)) : Uint8Array.from(input)
  const digest=new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256',bytes))
  check(Array.from(digest,v=>v.toString(16).padStart(2,'0')).join('')===sha256)
  return parse(bytes)
}
