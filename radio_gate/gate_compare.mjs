// Local JSON-lines bridge for gate_check.py. No file I/O or location labels.
import {once} from 'node:events'
import {createInterface} from 'node:readline'
import {Tracker} from './gate.mjs'

const lines = createInterface({input:process.stdin,crlfDelay:Infinity})
let weights
for await (const line of lines) {
  const packet = JSON.parse(line)
  if (weights === undefined) {
    new Tracker(packet)
    weights = packet
    process.stdout.write('ready\n')
    continue
  }
  if (!Array.isArray(packet)) throw new TypeError('Expected a walk')
  const tracker = new Tracker(weights)
  const values = Buffer.alloc(packet.length*64*4)
  const rows = packet.map(([t,v,base,target,score,pulse],i) => {
    const out = tracker.push({t,v,base,target,score,pulse})
    const features = tracker.features
    for (let j=0;j<64;j++) values.writeFloatLE(features[j],(64*i+j)*4)
    return [out.point,out.screen,out.gain,out.weight,out.enabled,out.accepted,out.stable,
      out.begin,out.age,out.scale]
  })
  const data = JSON.stringify({rows,features:values.toString('base64')})
  if (!process.stdout.write(data+'\n')) await once(process.stdout,'drain')
}
