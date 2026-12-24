// Local binary adapter. No samples written to disk. Header contains n and reset.
import {endianness} from 'node:os'
import {TimeModel,TemporalLive} from './live.mjs'
if(endianness()!=='LE') throw new Error('Little-endian runtime required')
let model, live, tick

function processBlock(b) {
  if(!model) {
    model=new TimeModel(JSON.parse(b.toString('utf8')))
    return
  }
  const n=b.readUInt32LE(0), reset=b.readUInt32LE(4), m=Math.ceil(n/2)
  if(reset){ live=new TemporalLive(model); tick=0 }
  let k=8
  function read(Type,size){
    const x=new Type(b.buffer,b.byteOffset+k,size)
    k+=size*Type.BYTES_PER_ELEMENT
    return x
  }
  const base=read(Float64Array,n*6),loc=read(Float64Array,m*26)
  const x=read(Float32Array,m*13*16*28),valid=read(Uint8Array,m*13)
  if(k!==b.length) throw new Error('Size')
  const out=new Float64Array(n*3+m*40)
  for(let i=0;i<n;i++) {
    const j=i>>1, p=i*6
    const frame={tick:tick++,base:base.subarray(p,p+3),delta:base.subarray(p+3,p+5),reference:base[p+5]}
    if(!(i%2)){
      frame.x=x.subarray(j*5824,(j+1)*5824)
      frame.valid=valid.subarray(j*13,(j+1)*13)
      frame.loc=loc.subarray(j*26,(j+1)*26)
    }
    const {position,decision}=live.step(frame)
    out.set(position,3*i)
    if(decision){
      out[n*3+j*40]=decision.index
      out.set(decision.outputs,n*3+j*40+1)
    }
  }
  process.stdout.write(Buffer.from(out.buffer))
}

// Length-prefixed messages let us feed a walk in short blocks without a temp file.
let buffer=Buffer.alloc(4), used=0, header=true
try {
  for await (const chunk of process.stdin) {
    let i=0
    while(i<chunk.length){
      const n=Math.min(chunk.length-i,buffer.length-used)
      chunk.copy(buffer,used,i,i+n)
      i+=n; used+=n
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
