// Private development traces come from the parent over stdin. Only aggregates leave this process.
import { readFileSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { performance } from 'node:perf_hooks'
import { Tracker } from './stream.mjs'

const models = ['route','session','mixed'].map(key =>
  JSON.parse(readFileSync(new URL('./weights-'+key+'.json',import.meta.url),'utf8')))
let total = 0, walks = 0
const stats=models.map(()=>({active:0, peak:0, wrong:0, absent:0, wrongFloor:0, missing:0}))
const elapsed=[]
const lineReader=createInterface({input:process.stdin,crlfDelay:Infinity})
for await (const line of lineReader) {
  const {mode,n,data}=JSON.parse(line)
  const bytes=Buffer.from(data,'base64')
  if (bytes.byteLength!==8*(17*n+24*Math.ceil(n/2))) throw Error('Malformed stream')
  const samples=new Float64Array(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength))
  function point(j){
    return Number.isFinite(samples[j]) ? [samples[j],samples[j+1],samples[j+2]] : null
  }
  const trackers=models.map(doc=>new Tracker(doc,mode))
  for (let i=0;i<n;i++){
    const s=point(8*i), view=point(8*i+3)
    const v=[samples[8*i+6],samples[8*i+7]]
    const k=n*8+Math.floor(i/2)*24
    const grid=i%2?null:Array.from({length:8},(_,j)=>point(k+j*3)??[0,0,0])
    for(let h=0;h<models.length;h++){
      const r=stats[h]
      const begin=performance.now()
      const location=trackers[h].update(s,view,v,grid)
      elapsed.push(performance.now()-begin)
      const match=point(n*8+Math.ceil(n/2)*24+i*9+h*3)
      if(!match||!location){
        r.missing+=Number(!match)
        r.absent+=Number(Boolean(match)!==Boolean(location))
        continue
      }
      if(!location.every(Number.isFinite))throw Error('Nonfinite returned')
      r.wrongFloor+=Number(location[2]!==match[2])
      const d=Math.hypot(location[0]-match[0],location[1]-match[1])
      r.peak=Math.max(r.peak,d)
      r.wrong+=Number(d>1e-6)
    }
  }
  for (let i=0;i<stats.length;i++)stats[i].active+=trackers[i].active
  walks++
  total+=n
}
elapsed.sort((a,b)=>a-b)
for(const s of stats)s.peak=Number(s.peak.toPrecision(6))
const us=[.5,.95,.99].map(q=>Math.ceil(1000*elapsed[Math.floor(q*elapsed.length)]))
console.log(JSON.stringify({walks,ticks:total,stats,microseconds:us}))
