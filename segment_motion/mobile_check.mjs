// Only for local developer verification. No marker labels, identifiers or files from stdin.
import fs from 'node:fs'
import readline from 'node:readline'
import {Tracker} from './stream.mjs'
import {network} from './network.mjs'

const model = JSON.parse(fs.readFileSync(new URL('./model.json',import.meta.url),'utf8'))
const net = network(model)
for await (const line of readline.createInterface({input:process.stdin, crlfDelay:Infinity})) {
  const rec=JSON.parse(line)
  if (rec.test) {
    process.stdout.write(JSON.stringify(rec.test.map(x=>net.predict(x)))+'\n')
    continue
  }
  const tracker=new Tracker(model,rec.mode,model.strength[rec.mode])
  let max=0
  const view=rec.rows.map(row=>{
    const value=tracker.update(...row)
    max=Math.max(max,tracker.size)
    if (value!==null && (value.length!==3 || !Array.from(value).every(Number.isFinite)))
      throw new Error('nonfinite output')
    return value ? Array.from(value) : null
  })
  process.stdout.write(JSON.stringify({max,view})+'\n')
}
