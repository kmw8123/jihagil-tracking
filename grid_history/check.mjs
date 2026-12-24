// Local binary replay only. No survey, trace, or per-tick output is saved.
import {endianness} from 'node:os'
import {JointGrid} from '../grid_mobile/grid.mjs'
import {GridHistory,SurveyFloor} from './history.mjs'

if(endianness()!=='LE') throw new Error('Little-endian replay required')
let net,tracker,tick
const floors=new Map()
const clock=()=>process.hrtime.bigint()

function processBlock(b){
  if(!net){net=new JointGrid(JSON.parse(b.toString('utf8'))); return}
  const x=new Float64Array(b.buffer,b.byteOffset,b.length/8)
  let p=0
  function take(n){const a=x.subarray(p,p+n); p+=n; return a}
  const [action,id,n,w,h,m]=take(6)
  if(action===1){
    if(id===1) floors.clear()
    const bank=take(4*n)
    const floor=new SurveyFloor({bank,mag:take(n*3),wifi:take(n*w),ble:take(n*h),stencil:take(3*m)})
    floors.set(id,{floor,bank})
  } else {
    if(action===2){tracker=new GridHistory(); tick=0}
    const {bank,floor}=id?floors.get(id):{bank:null,floor:null}
    if(n!==(floor?.n??0)) throw new RangeError('Grid length')
    const stride=5+32+2+n
    const out=Buffer.alloc(m*(8*stride+28*n))
    const a=new Float64Array(out.buffer,out.byteOffset,m*stride)
    const rows=new Float32Array(out.buffer,out.byteOffset+m*stride*8,7*n*m)
    for(let i=0;i<m;i++){
      const [start,arc,ok]=take(3),u=take(2)
      const frame={tick,start,arc,ok,u,floor,mag:take(3),wifi:take(w),ble:take(h)}
      const pos=i*stride
      const begin=clock()
      const r=tracker.step(frame)
      const middle=clock()
      let j=0
      const grid=net.rank(tick,bank,r?.mats,r?.aux,({valid,features})=>{
        if(valid) a[pos+5+32-8+j++]=features[0]
      })
      const end=clock()
      a[pos+37]=Number(middle-begin)
      a[pos+38]=Number(end-begin)
      if(j!==grid.candidates.length) throw new Error('Candidate count')
      for(let k=0;k<j;k++) a.set(grid.candidates[k],pos+5+3*k)
      if(r){
        a.set(r.aux,pos)
        a.set(r.mats[0],pos+39)
        for(let k=0;k<7;k++) rows.set(r.mats[k+1],(7*i+k)*n)
      }
      tick+=2
    }
    process.stdout.write(out)
  }
  if(p!==x.length) throw new Error('Unexpected input length')
}

let buffer=Buffer.alloc(4), used=0, header=true
try {
  for await (const chunk of process.stdin) {
    let i=0
    while(i<chunk.length){
      const n=Math.min(chunk.length-i,buffer.length-used)
      chunk.copy(buffer,used,i,i+n)
      i+=n
      used+=n
      if(used===buffer.length) {
        if(header) buffer=Buffer.alloc(buffer.readUInt32LE())
        else { processBlock(buffer); buffer=Buffer.alloc(4) }
        used=0
        header=!header
      }
    }
  }
  if(used || !header) process.exitCode=1
} catch { process.exitCode=1 }
