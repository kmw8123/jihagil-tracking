// Cross-language test adapter. Records pass through an anonymous binary pipe.
import {endianness} from 'node:os'
import {JointGrid} from './grid.mjs'

if(endianness()!=='LE') throw new Error('The replay pipe needs little-endian arrays')
let net
function processBlock(b){
  if(!net){
    net=new JointGrid(JSON.parse(b.toString('utf8')))
    return
  }
  const n=b.readUInt32LE(0), m=b.readUInt32LE(4)
  if(b.length!==8*(1+4*n+5*m+8*n*m)) throw new RangeError('Malformed grid')
  const values=new Float64Array(b.buffer,b.byteOffset+8,b.length/8-1)
  const bank=values.subarray(0,4*n)
  const out=Buffer.alloc(8*m*Math.min(8,n)*36)
  const d=new Float64Array(out.buffer,out.byteOffset,out.length/8)
  let p=0
  for(let j=0;j<m;j++){
    const q=4*n+5*m+8*j*n
    const mats=Array.from({length:8},(_,i)=>values.subarray(q+i*n,q+(i+1)*n))
    const aux=values.subarray(4*n+5*j,4*n+5*(j+1))
    const start=p
    const grid=net.rank(2*j,bank,mats,aux,({x,y,valid,raw,score,features})=>{
      d[p++]=x; d[p++]=y; d[p++]=Number(valid); d[p++]=raw; d[p++]=score
      d.set(features,p); p+=31
    })
    let count=0
    for(let u=start;u<p;u+=36) if(d[u+2]===1){
      const [x,y,score]=grid.candidates[count++]
      if(x!==d[u] || y!==d[u+1] || score!==d[u+4]) throw new Error('Candidate output')
    }
    if(grid.candidates.length!==count) throw new Error('Candidate length')
  }
  if(p!==d.length) throw new Error('Grid length')
  process.stdout.write(out)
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
