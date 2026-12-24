// Length-prefixed local binary pipe. Never save observations or model output.
import {endianness} from 'node:os'
import {TimeModel} from '../temporal_live/live.mjs'
import {TemporalGrid} from './stream.mjs'

if(endianness()!=='LE') throw new Error('The local replay adapter needs little-endian arrays')
let net, live, tick
function processBlock(b){
  if(!net) {
    net=new TimeModel(JSON.parse(b.toString('utf8')))
    return
  }
  const n=b.readUInt32LE(0), m=Math.ceil(n/2)
  if(b.readUInt32LE(4)) { live=new TemporalGrid(net); tick=0 }
  if(tick%2 || b.length!==8*(1+6*n+24*m)) throw new Error('Packet boundaries')
  const input=new Float64Array(b.buffer,b.byteOffset+8,n*6+m*24)
  const size=8*(3*n+66*m)
  const out=Buffer.alloc(size+(5824*4+13)*m)
  const screen=new Float64Array(out.buffer,out.byteOffset,3*n+66*m)
  const x=new Float32Array(out.buffer,out.byteOffset+size,5824*m)
  const ok=new Uint8Array(out.buffer,out.byteOffset+size+5824*4*m,13*m)
  for(let j=0;j<n;j++){
    const p=j*6, w=j>>1
    const frame={tick,base:input.subarray(p,p+3),delta:input.subarray(p+3,p+5),reference:input[p+5]}
    if(tick%2===0){
      const candidates=[]
      for(let i=0;i<8;i++){
        const idx=n*6+w*24+3*i
        candidates.push(input.subarray(idx,idx+3))
      }
      frame.grid={tick,candidates}
    }
    const {position,evidence,decision}=live.step(frame)
    screen.set(position,3*j)
    if(evidence){
      screen[3*n+w*40]=decision.index
      screen.set(decision.outputs,3*n+w*40+1)
      screen.set(evidence.loc,3*n+40*m+26*w)
      x.set(evidence.x,w*5824)
      ok.set(evidence.valid,w*13)
    }
    tick++
  }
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
