import {InputStream} from './input.mjs'
import {createInterface} from 'node:readline'
let stream
const input=createInterface({input:process.stdin,crlfDelay:Infinity})
let worst=Array(24).fill(0),err=0,walks=0,ticks=0,valid=0,featureDiff=0
for await(const line of input){
 const row=JSON.parse(line)
 if('start' in row){walks++;stream=new InputStream(row.start);continue}
 const {obs,x,ok,heading}=row
 const got=stream.step(obs)
 ticks++
 if(got.ok!==ok)throw Error("Validity mismatch")
 if(ok){valid++;err=Math.max(err,Math.abs(got.heading-heading))}
 for(let i=0;i<24;i++){
   const delta=Math.abs(got.x[i]-x[i])
   if(delta>1e-6)featureDiff++
   if(!Number.isFinite(delta))throw Error("Invalid feature")
   worst[i]=Math.max(worst[i],delta)
 }
}
console.log(JSON.stringify({walks,ticks,valid,featureDiff,worst,err}))
