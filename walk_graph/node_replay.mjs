// Test adapter only. Local stdin/stdout pipes, no files or network.
import {readFileSync} from 'node:fs';
import {performance} from 'node:perf_hooks';
import {Reliability,WalkDisplay} from './mobile.mjs';
const data=readFileSync(0);
const size=data.readUInt32LE(0);
const model=new Reliability(data.buffer.slice(data.byteOffset+4,data.byteOffset+4+size));
let offset=size+4;
const output=[];
while (offset<data.byteLength) {
  const frames=data.readUInt32LE(offset);
  offset+=4;
  const display=new WalkDisplay(model);
  for (let j=0;j<frames;j++) {
    const f=Array.from({length:29}, (_,i)=>data.readDoubleLE(offset+8*i));
    offset+=8*f.length;
    const level=f[1];
    const inputs=Number.isNaN(level) ? null : {
      level,base:f.slice(2,4),graph:f.slice(4,6),near:f.slice(6,8),movement:f.slice(8,10),
      fresh:Boolean(f[10]),x:f.slice(11,17),y:f.slice(17,23),map:f.slice(23,29)
    };
    const start=performance.now();
    const estimate=display.tick(f[0],inputs);
    const elapsed=performance.now()-start;
    if (estimate) output.push(...estimate.position,...estimate.score,elapsed);
    else output.push(NaN,NaN,NaN,NaN,NaN,elapsed);
  }
}
if (offset!==data.byteLength) throw Error('Bad packet length');
const bytes=Buffer.alloc(output.length*8);
output.forEach((v,i)=>bytes.writeDoubleLE(v,i*8));
process.stdout.write(bytes);
