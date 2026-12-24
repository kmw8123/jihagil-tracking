// In-memory read of the app's own GLB floor clips and its final scene export.
import {readFileSync} from 'node:fs'
import {createRequire} from 'node:module'
import {join} from 'node:path'
import assert from 'node:assert/strict'
import {hash} from '../station_system/source.mjs'

export async function decoder(app){
  const dir=app.path('public/draco')
  const script=join(dir,'draco_wasm_wrapper.js')
  const mod={exports:{}}
  // Same vendored decoder and local WASM as the app's offline model reader.
  const init=Function('module','exports','require','__dirname','__filename',
    readFileSync(script,'utf8')+'\nreturn module.exports')
  return await init(mod,mod.exports,createRequire(import.meta.url),dir,script)(
    {wasmBinary:readFileSync(join(dir,'draco_decoder.wasm'))})
}

export function* scene(bytes){
  const length=bytes.readUInt32LE(0)
  const header=JSON.parse(bytes.toString('utf8',4,4+length))
  let off=4+length
  for(const {role,vertices,indices} of header.parts){
    const points=new Float32Array(bytes.buffer,bytes.byteOffset+off,vertices*3)
    off+=vertices*12
    const ids=new Uint32Array(bytes.buffer,bytes.byteOffset+off,indices)
    off+=indices*4
    yield {role,points,ids}
  }
  assert.equal(off,bytes.length)
}

function* clip(d,decoder,bytes){
  const n=bytes.readUInt32LE(12),base=n+28
  const doc=JSON.parse(bytes.toString('utf8',20,20+n))
  assert.equal(doc.nodes.length,1)
  const node=doc.nodes[0],m=node.matrix
  assert.equal(m.length,16)
  for(const part of doc.meshes[node.mesh].primitives){
    const ext=part.extensions.KHR_draco_mesh_compression
    const bv=doc.bufferViews[ext.bufferView]
    const data=new Int8Array(bytes.buffer,bytes.byteOffset+base+(bv.byteOffset??0),bv.byteLength)
    const mesh=new d.Mesh()
    try{
      assert(decoder.DecodeArrayToMesh(data,data.length,mesh).ok())
      const attr=decoder.GetAttributeByUniqueId(mesh,ext.attributes.POSITION)
      const n=3*mesh.num_points(),k=3*mesh.num_faces()
      const ptr=d._malloc(4*Math.max(n,k))
      try{
        decoder.GetAttributeDataArrayForAllPoints(mesh,attr,d.DT_FLOAT32,4*n,ptr)
        const points=new Float32Array(d.HEAPF32.buffer,ptr,n).slice()
        for(let j=0;j<n;j+=3){
          const x=points[j],y=points[j+1],z=points[j+2]
          for(let a=0;a<3;a++)points[j+a]=m[a]*x+m[4+a]*y+m[8+a]*z+m[12+a]
        }
        decoder.GetTrianglesUInt32Array(mesh,k*4,ptr)
        yield {role:'source',points,ids:new Uint32Array(d.HEAPU32.buffer,ptr,k).slice()}
      }finally{d._free(ptr)}
    }finally{d.destroy(mesh)}
  }
}

export function* original(app,station,sha,d,counts={}){
  const src=app.models[station].find(r=>r.sha256===sha)
  assert(src)
  const decoder=new d.Decoder()
  try{
    for(const lev of src.levels){
      const bytes=readFileSync(app.path('public',lev.url))
      assert.equal(hash(bytes),lev.sha256)
      let count=0
      for(const part of clip(d,decoder,bytes)){count+=part.ids.length/3;yield part}
      assert(count>0)
      if(count!==lev.triangles)counts[lev.id]={catalog:lev.triangles,decoded:count}
    }
  }finally{d.destroy(decoder)}
}

// Intersect a segment with a triangle, without back-face culling.
const sub=(u,v)=>[u[0]-v[0],u[1]-v[1],u[2]-v[2]]
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
export function hit([a,b,c],origin,dir){
  const u=sub(b,a),v=sub(c,a),p=cross(dir,v),d=dot(u,p)
  if(Math.abs(d)<1e-10)return false
  const t=sub(origin,a),q=cross(t,u)
  const r=dot(t,p)/d,s=dot(dir,q)/d,k=dot(v,q)/d
  return r>=-1e-6&&s>=-1e-6&&r+s<=1.000001&&k>=0&&k<=1
}

export function inspect(meshes,points){
  const radius=.65
  for(const {points:v,ids:f,role} of meshes){
    for(let i=0;i<f.length;i+=3){
      const k=f[i]*3,j=f[i+1]*3,l=f[i+2]*3
      const x1=Math.min(v[k],v[j],v[l])-radius,x2=Math.max(v[k],v[j],v[l])+radius
      const z1=Math.min(v[k+2],v[j+2],v[l+2])-radius,z2=Math.max(v[k+2],v[j+2],v[l+2])+radius
      for(const r of points){
        const [x,y,z]=r.origin
        if(x<x1||x>x2||z<z1||z>z2||Math.min(v[k+1],v[j+1],v[l+1])>y+1.5||
            Math.max(v[k+1],v[j+1],v[l+1])<y-.3)continue
        const tri=[k,j,l].map(n=>[v[n],v[n+1],v[n+2]])
        const normal=cross(sub(tri[1],tri[0]),sub(tri[2],tri[0]))
        const sy=normal[1]/Math.hypot(...normal)
        if(sy>.68&&(role==='source'||role==='floor'||role==='stair')){
          r.floor.push(tri)
        }
        if(Math.abs(sy)<.68)r.faces.push({tri,role})
      }
    }
  }
}

export function profile({origin:[x,y,z],floor,faces},[dx,dz],pitch){
  const on=d=>floor.some(t=>hit(t,[x+d*dx,y+.285,z+d*dz],[0,-.57,0]))
  const barrier=d=>[.35,.85,1.35].map(h=>faces.some(({tri})=>hit(tri,[x,y+h,z],[dx*d,0,dz*d])))
  return {base:on(0),foot:[1,2,3,4].map(k=>on(k*pitch)),adjacent:barrier(pitch),near:barrier(4*pitch)}
}

// Look for source geometry in the body-clearance stencil used by physical-raster.
// Distinguish side clearance from a wall intersecting the intended travel segment.
export function clearance({origin:[x,y,z],faces,floor},[dx,dz],pitch){
  x+=dx*pitch
  z+=dz*pitch
  const half=pitch/2
  const scan=(a,b,h)=>{
    const origin=[x+a*pitch,y+h,z+b*pitch]
    if(floor.some(t=>hit(t,origin,[0,1.73-h,0])))return true
    const first=Math.ceil((y+h)/half),last=Math.floor((y+1.73)/half)
    return faces.some(({tri})=>{
      for(let j=first;j<=last;j++){
        const v=j*half
        for(const d of [-1,0,1]){
          if(hit(tri,[origin[0]-half,v,origin[2]+d*half],[pitch,0,0])||
              hit(tri,[origin[0]+d*half,v,origin[2]-half],[0,0,pitch]))return true
        }
      }
      return false
    })
  }
  return {center:scan(0,0,.276),side:[[1,0],[-1,0],[0,1],[0,-1]].some(([a,b])=>scan(a,b,.461))}
}
