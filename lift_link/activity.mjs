// One independent activity per message. No labels, person or device ID in the pipe.
import assert from 'node:assert/strict';
import {createInterface} from 'node:readline';
import {readFileSync} from 'node:fs';
import {loadWeights} from '../carry_pressure/portable.mjs';
import {LiftDetector} from './detector.mjs';
const meta=JSON.parse(readFileSync(new URL('../carry_pressure/portable.json',import.meta.url)));
const model=await loadWeights(readFileSync(process.argv[2]),meta.package.sha256);
function parse(text,n){
 const b=Buffer.from(text,'base64'),out=[];
 assert(b.length%(n*8)===0);
 for(let i=0;i<b.length;i+=n*8)
   out.push(Array.from({length:n},(_,j)=>b.readDoubleLE(i+j*8)));
 return out;
}
for await(const line of createInterface({input:process.stdin})){
 const {a,g,p}=JSON.parse(line);
 const all={acc:parse(a,4),gyro:parse(g,4),pressure:parse(p,2)};
 const first=Math.min(...Object.values(all).map(r=>r[0]?.[0]??Infinity));
 const last=Math.max(...Object.values(all).map(r=>r.at(-1)?.[0]??0));
 // Keep unusable packets in the denominator. Report only aggregate clock
 // diagnostics. Never translate clocks separately to force an overlap.
 if(!Number.isFinite(first)||first<0||last<first||(last-first>=1800&&!process.argv.includes('--long'))){
   const issue=!Number.isFinite(first)?'empty':first<0?'negative_clock':'time_span';
   console.error(issue, ...Object.values(all).map(v=>[v.length,v.length?Math.round(v.at(-1)[0]-v[0][0]):0]));
   console.log(JSON.stringify({usable:false,seen:[],unfiltered:[],issue}));
   continue;
 }
 const detector=new LiftDetector(model);
 const start=Math.ceil(first*2),end=Math.ceil(last*2),ix={acc:0,gyro:0,pressure:0};
 const seen=new Set(),unfiltered=new Set();
 let usable=false;
 for(let j=start;j<=end;j++){
   const ms=j*500,batch={};
   for(const [k,r] of Object.entries(all)){
     const from=ix[k];
     while(ix[k]<r.length&&r[ix[k]][0]<=ms/1000)ix[k]++;
     batch[k]=r.slice(from,ix[k]);
   }
   const obs=detector.update(ms,batch);
   if(obs.label==='ElevatorUp'||obs.label==='ElevatorDown')
     unfiltered.add(obs.label==='ElevatorUp'?1:-1);
   if(obs.direction)seen.add(obs.direction);
   const b=detector.pressure;
   if(b.length>=8&&b.at(-1)[0]-b[0][0]>1)usable=true;
 }
 console.log(JSON.stringify({usable,seen:[...seen],unfiltered:[...unfiltered]}));
}
