import {test} from 'node:test'
import assert from 'node:assert/strict'
import {HeadingBias,buildingAxis,rotate} from './bias.mjs'
const rad=Math.PI/180
const structure=[[0,3],[-5,0],[0,-4],[7,0]]
const trial=()=>new HeadingBias(buildingAxis(structure))
function march(axis,angle,len,count=18){
 const t=new HeadingBias(axis)
 const input=rotate(len,0,angle*rad)
 let p=[0,0]
 for(let i=0;i<count;i++){
   const v=t.push(500*i,...input)
   assert(Math.abs(Math.hypot(...v)-len)<1e-10)
   p=p.map((x,j)=>x+v[j])
 }
 return {p,t}
}
test('Oblique corridors and both signs, no change to length',()=>{
 for(const a of [-32,0,22.1,67.8,112]){
  const axis=buildingAxis(structure.map(v=>rotate(...v,a*rad)))
  for(const error of [-6.8,-3,0,2.45,8]){
   const {t,p}=march(axis,a+error,.65)
   assert(t.reliable)
   assert(Math.abs(t.bias-error)<1e-6)
   assert(Math.abs(rotate(...p,-a*rad)[1])<.35)
  }
 }
})
test('No dominant axis, diagonal path and single edge stay unchanged',()=>{
 const unknown=buildingAxis([[1,0],[1,1],[0,1],[-1,1]])
 assert(unknown.concentration<.5)
 for(const a of [unknown,buildingAxis([[5,0]]),buildingAxis([])]){
   const {t}=march(a,4,.5)
   assert.equal(t.enabled,false)
   assert.equal(t.bias,0)
 }
 const diagonal=march(buildingAxis(structure),28,.6)
 assert.equal(diagonal.t.bias,0)
})
test('Past frames and resets do not use later heading evidence',()=>{
 const t=trial()
 for(let i=1;i<11;i++)t.push(i*500,.70,.033)
 assert(t.reliable)
 assert.equal(t.push(5500,null,null),null)
 assert.equal(t.bias,0)
 assert.deepEqual(t.push(6000,.80,.022),[.80,.022])
 assert.throws(()=>t.push(6000,.2,.03))
 for(let i=13;i<21;i++)t.push(i*500,.70,.033)
 assert(t.reliable)
 assert.deepEqual(t.push(11000,.70,.033),[.70,.033])
 assert.equal(t.bias,0)
 assert.deepEqual(t.push(11500,0,0),[0,0])
})
test('Repeated reversals do not establish a straight heading',()=>{
 const t=trial()
 for(let i=1;i<151;i++){
    const d=i%2?1:-1
    const v=t.push(i*100,.16*d,.01*d)
    assert.deepEqual(v,[.16*d,.01*d])
 }
 assert.equal(t.reliable,false)
})
test('Curved movement is not snapped to eight directions',()=>{
 const t=trial()
 for(let k=0;k<120;k++){
   const v=rotate(.2,0,(21+5*Math.sin(k/7))*rad)
   const result=t.push(200*k,...v)
   assert.deepEqual(result,v)
 }
})
