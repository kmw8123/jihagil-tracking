// Independent replay on a pinned local app source. No installed file is changed.
import {strict as assert} from 'node:assert'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {stripTypeScriptTypes} from 'node:module'

const key=s=>createHash('sha256').update(s).digest('hex')
const old='c0b88bfc50f1cb270b71f9ddd3bf967b780d843e373817d8a83d219fe5fba77f'
const revised='7ac881a555f5bfc3debdbb27502e812affb61932f2d28e76046188dfc7a8224a'
const source=readFileSync(process.argv[2],'utf8').replaceAll('\r\n','\n')
assert.equal(key(source),old,'Requires the frozen pre-patch PC source')

function guard(text){
  const change=(before,after)=>{
    assert.equal(text.split(before).length,2)
    text=text.replace(before,after)
  }
  change('walk(from:Walker,x:number,z:number,metres:number):Walker',
         'walk(from:Walker,x:number,z:number,metres:number,stepFree=false):Walker')
  change('const p=this.surface.walk(w,x,z,metres);',
         'const p=this.surface.walk(w,x,z,metres,this.stepFree);')
  const next='      const next:XYZ=[px,this.cells[4*j+2]/1000,pz];'
  change(next,'      if(stepFree&&j!==i&&Math.abs(this.cells[4*j+2]-this.cells[4*i+2])>65)return from;\n'+next)
  assert.equal(key(text),revised,'The model and the tested app patch disagree')
  return text
}

async function load(text){
  const body=Buffer.from(stripTypeScriptTypes(text),'utf8').toString('base64')
  return import('data:text/javascript;base64,'+body)
}

function check(mod,height,distance,stepFree,corrected){
  const s=Object.create(mod.StationSurface.prototype)
  s.pitch=.15
  s.cells=Int16Array.from([0,0,0,0,1,0,height,0,2,0,0,0])
  s.links=Int32Array.from([1,-1,-1,-1,2,0,-1,-1,-1,1,-1,-1])
  s.data={pitch:s.pitch,gates:[]}
  const from=Object.freeze({point:Object.freeze([0,0,0]),i:0,paid:-1,arrived:false})
  const out=s.walk(from,1,0,distance,stepFree)
  if(corrected && stepFree && Math.abs(height)>65)assert.equal(out,from)
  else assert.equal(out.i,Math.round(distance/s.pitch))
}

const original=await load(source)
const updated=await load(guard(source))
let count=0
for(const h of [-83,-66,-65,65,66,83])for(const d of [.15,.30])for(const choice of [true,false]){
  check(original,h,d,choice,false)
  check(updated,h,d,choice,true)
  count++
}
console.log('Matched both source versions. Paired movement cases',count)
