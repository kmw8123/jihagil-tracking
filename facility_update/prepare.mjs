// Local-only cache of the app export and ground surface test fixtures.
import {createHash} from 'node:crypto'
import {readFileSync,writeFileSync,mkdirSync,existsSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {serialize,deserialize} from 'node:v8'
import {gzipSync,gunzipSync} from 'node:zlib'
import assert from 'node:assert/strict'
import {stations} from './stations.mjs'
import {scenes} from './scenes.mjs'
export const home=f=>new URL(f,import.meta.url)
export const read=f=>JSON.parse(readFileSync(home(f),'utf8'))
export const sha=x=>createHash('sha256').update(x).digest('hex')
export const sum=f=>sha(readFileSync(home(f),'utf8').replaceAll('\r\n','\n'))
export const sources=files=>Object.fromEntries(files.map(f=>[f,sum(f)]))
export const files=['scenes.mjs','surface.mjs','stations.mjs','maps/shared.mjs','maps/mobile.mjs',
 '../mobile_links/load.mjs','../landing_session/config.mjs','../mobile_links/report.json']
export const folder=join(process.env.LOCALAPPDATA,'Jihagil','facility-dev-'+sha(JSON.stringify(sources(files))).slice(0,12))
export function open(key){
  const q=deserialize(gunzipSync(readFileSync(join(folder,key+'.gz'))))
  assert.deepEqual(q.source,sources(files))
  return q
}
if(import.meta.url===pathToFileURL(resolve(process.argv[1])).href){
  mkdirSync(folder,{recursive:true})
  const source=sources(files)
  await stations((map,probe)=>{
    const data=[...scenes(map,probe)]
    const file=join(folder,map.key+'.gz')
    if(!existsSync(file))writeFileSync(file,gzipSync(serialize({map,data,source})),{flag:'wx'})
    const check=open(map.key)
    assert.deepEqual(check.data,data)
    assert.deepEqual(check.map,map)
    console.log(map.key,data.length)
  })
}
