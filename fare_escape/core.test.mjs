import test from 'node:test'
import assert from 'node:assert/strict'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {scan,local,flood,replay} from './core.mjs'
const {StationSurface,offset}=await import(pathToFileURL(resolve('../station-guide/artifacts/line1/dec25/pc-check/final.ts')))
function room(mode){
 const rows=[],pitch=.15,width=25
 for(let z=-3;z<=3;z++)for(let x=-12;x<=12;x++){
   rows.push(x,z,mode==='steep'&&x>=1?400:0,0)
 }
 const axis=Array.from({length:7},(_,i)=>[(i-3)*pitch-.025,(i-3)*pitch+.025])
 const readerGaps=mode==='diagonal'?axis:mode==='narrow'?[[-.12,.12]]:[[-1,1]]
 const b={a:[.075,0,1],b:[.075,0,-1],lane:[.075,0,0],normal:[1,0],body:1,readerGaps}
 const data={station:'lab',count:rows.length/4,levels:['1F'],pitch,routes:{},gates:[b],stairs:[],escalators:[]}
 const map=new StationSurface(data,new Int16Array(rows).buffer)
 const source=map.nearest([-1.2,0,0]),target=map.nearest([1.2,mode==='steep'?.4:0,0])
 assert(source>=0&&target>=0)
 if(mode==='reverse'||mode==='manual'||mode==='closed'){
   map.manualRun=new Uint8Array(data.count)
   map.wrongWay=new Uint8Array(data.count*4)
   for(let row=0;row<7;row++){
     const i=row*width+12
     if(mode==='reverse')map.wrongWay[i*4]=1
     if(mode==='manual')map.manualRun[i+1]=1
     if(mode==='closed')map.blockers.add(i+1)
   }
   b.readerGaps=[[-.12,.12]]
 }
 if(mode==='short')map.fare.fill(0)
 return {map,source,target}
}
function inspect(mode){
 const {map:m,source,target}=room(mode)
 const {blocked,stats}=scan(m,offset)
 const {parent}=flood(m,blocked,[source])
 const field=m.field(target)
 const v=replay(m,parent,target,field)
 return {stats,path:v,side:local(m,blocked),field:field[source]>=0}
}
test('full-width reader charges all axial and diagonal moves',()=>{
 const r=inspect('all')
 assert.equal(r.side.verified,1)
 assert.equal(r.side.sideLeaks,0)
 assert.equal(r.stats.unpaidAxis+r.stats.unpaidDiagonal,0)
 assert.equal(r.path,null)
 assert(!r.field)
})
test('narrow reader leaves an actual non-charging passage in the virtual station',()=>{
 const r=inspect('narrow')
 assert(r.stats.unpaidAxis>0)
 assert(r.path.ok&&!r.path.fieldAllows)
 assert.equal(r.side.verified,1)
 assert.equal(r.side.sideLeaks,1)
})
test('a diagonal-only disagreement survives a complete walk and is not an axis defect',()=>{
 const r=inspect('diagonal')
 assert.equal(r.stats.unpaidAxis,0)
 assert(r.stats.unpaidDiagonal>0)
 assert.equal(r.path.mismatch,'diagonal')
 assert(r.path.diag&&r.path.ok)
 assert.equal(r.side.sideDiagonal,1)
})
test('one way restrictions, walls, steep drops and manual connectors remain impassable',()=>{
 for(const mode of ['reverse','closed','steep','manual']){
    const r=inspect(mode)
    assert.equal(r.path,null,mode)
    assert.equal(r.side.sideLeaks,0,mode)
 }
})
test('field connectivity does not imply absence of readers in physical movement',()=>{
 const r=inspect('short')
 assert.equal(r.field,true)
 assert.equal(r.path,null)
 assert.equal(r.side.alreadyOpen,1)
})
test('a candidate crossing cannot be confirmed if a real reader is restored',()=>{
 const {map:m,source,target}=room('diagonal')
 const a=scan(m,offset)
 const {parent}=flood(m,a.blocked,[source])
 assert(replay(m,parent,target,m.field(target)).ok)
 m.data.gates[0].readerGaps=[[-1,1]]
 assert.equal(replay(m,parent,target,m.field(target)).ok,false)
})
