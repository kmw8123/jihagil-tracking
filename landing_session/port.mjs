// Private pre-binned AICOS replay. No recording or user identifier on stdout.
import {createInterface} from 'node:readline'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {Locomotion} from './locomotion.mjs'
const model=JSON.parse(readFileSync(process.argv[2]))
const hash=createHash('sha256')
let records=0,windows=0
for await(const line of createInterface({input:process.stdin})){
  const buf=Buffer.from(line,'base64')
  if(buf.length%32)throw Error('Invalid data')
  const s=new Locomotion(model),valid=[],fired=[]
  for(let i=0;i<buf.length;i+=32){
    const row=Array.from({length:4},(_,k)=>buf.readDoubleLE(i+8*k))
    const out=s.bin(row.every(Number.isFinite)?row:null)
    if(out){valid.push(+out.valid);fired.push(+out.active)}
  }
  const n=Buffer.alloc(8);n.writeUInt32LE(valid.length)
  hash.update(n);hash.update(Buffer.from(valid));hash.update(Buffer.from(fired))
  records++;windows+=valid.length
}
console.log(JSON.stringify({records,windows,decision:hash.digest('hex')}))
