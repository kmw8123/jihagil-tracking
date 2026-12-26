// Batch transport only. Replay each record with no access to subsequent positions or truths.
import {readFileSync} from 'node:fs'
import {buildingAxis,HeadingBias,rotate} from './bias.mjs'
const {vectors,walks}=JSON.parse(readFileSync(0,'utf8'))
const axis=buildingAxis(vectors)
const results=[]
for(const rows of walks){
 const cases=[]
 for(const angle of [0,3,-3]){
   const model=new HeadingBias(axis)
   const trace=[]
   for(const [ms,x,y] of rows){
     if(x===null||y===null){
       model.push(ms,null,null);trace.push(null);continue
     }
     const v=rotate(x,y,angle*Math.PI/180)
     const q=model.push(ms,...v)
     trace.push([v[0],v[1],q[0],q[1],Number(model.reliable)])
   }
   cases.push(trace)
 }
 results.push(cases)
}
process.stdout.write(JSON.stringify({axis,results}))
