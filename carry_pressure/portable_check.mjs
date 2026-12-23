// Node is only used for the local, pipe-only parity harness.
import {createInterface} from 'node:readline'
import {features,loadWeights} from './portable.mjs'

function decode(b,width){
  const bytes=Buffer.from(b,'base64')
  if(bytes.length%(8*width)) throw new Error('Invalid packet width')
  return Array.from({length:bytes.length/(8*width)},(_,i)=>
    Array.from({length:width},(_,j)=>bytes.readDoubleLE(8*(i*width+j))))
}

let forest
for await(const line of createInterface({input:process.stdin,crlfDelay:Infinity})){
  const msg=JSON.parse(line)
  if(!forest){
    forest=await loadWeights(Buffer.from(msg.blob,'base64'),msg.sha256)
    console.log('true')
    continue
  }
  const rows=msg.frame!==undefined ? decode(msg.frame,36) :
    [features(decode(msg.a,4),decode(msg.g,4),decode(msg.p,2))]
  const response=rows.map(x=>{
    const natural=forest.predict(x), masked=forest.predict([...x.slice(0,24),...Array(12).fill(0)])
    return [x,[natural.id,...natural.probabilities],[masked.id,...masked.probabilities]]
  })
  console.log(JSON.stringify(response))
}
