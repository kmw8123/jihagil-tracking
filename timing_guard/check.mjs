// Local child of audit.py. Anonymous pipes only, no persistent output.
import { SensorClock } from './clock.mjs'
import { createInterface } from 'node:readline'

for await (const line of createInterface({input:process.stdin,crlfDelay:Infinity})) {
  const {start,n,packets}=JSON.parse(line)
  const clock=new SensorClock(start)
  const src=[]
  for (const [k,rows] of Object.entries(packets))
    for (const [t,...x] of rows) src.push({k,t,x})
  src.sort((a,b)=>a.t-b.t)
  const out={imu:[],ahrs:[],pressure:[],gps:[],mag:[],valid:[]}
  let a=0
  for (let j=0;j<=n;j++) {
    while (a<src.length && src[a].t<=clock.next) {
      const {k,t,x}=src[a++]
      clock.accept(k,t,t,x)
    }
    const row=clock.close(clock.next)
    for (const [u,v] of row.imu) out.imu.push([...three(u),...three(v)])
    out.pressure.push(row.pressure)
    if (row.first) continue
    for (const x of row.ahrs) out.ahrs.push(three(x))
    out.gps.push(three(row.gps))
    out.mag.push(three(row.mag))
    out.valid.push(row.valid)
  }
  process.stdout.write(JSON.stringify(out)+'\n')
}
function three(x){ return x ?? [null,null,null] }
