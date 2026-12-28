import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {createHash} from 'node:crypto'
import {source} from '../../station_system/source.mjs'
import {distance,vector} from '../surface.mjs'

export const gap=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]))
const same=(a,b)=>assert.ok(gap(a,b)<1e-7,'Coordinate mismatch')

// Evaluation-only copy of the original app animation. No pressure inversion.
export async function animation(root){
  const hashes=JSON.parse(readFileSync(new URL('../../mobile_links/report.json',import.meta.url))).source.app
  function verified(name){
    const bytes=readFileSync(join(root,name))
    assert.equal(createHash('sha256').update(bytes).digest('hex'),hashes[name])
    return bytes
  }
  verified('src/domain/interchange.ts')
  const station=await source(root)
  try{
    const api=await station.load('domain/interchange')
    const sites={}
    for(const name of ['ddp','wangsimni']){
      const doc=JSON.parse(verified('src/data/'+name+'.json'))
      sites[name]={api,engine:api.compileStation(doc)}
    }
    return sites
  }finally{await station.close()}
}

const valid=(p,a)=>p.floor===a.floor&&p.paid===a.paid&&gap(p.point,a.point)<.30
function verifyEnd(engine,probe,ref){
  const {point,floor,paid}=ref
  const stop=engine.walk({p:point,floor,paid,crossings:0},0,0)
  assert.ok(stop&&stop.floor===floor&&stop.paid===paid&&!stop.crossings)
  same(stop.p,point)
  const projected=probe(ref,[point])
  assert.ok(projected&&projected.paid===paid&&!projected.crossings)
  same(projected.point,point)
}

// Replay signed 3D progress at the same speed and cadence as dataset.mjs.
function rebuild(entry,link,site){
  const {engine,api}=site
  const a=link.from.point,b=link.to.point
  const d=distance(a,b)
  assert.ok(d>=.15)
  const input=vector(a,b).map(v=>v/d)
  const s=api.nearby(engine,{p:entry.point,floor:entry.floor,paid:entry.paid,crossings:0},
    'steps',undefined,input)
  assert.ok(s&&s.link.kind==='stairs'&&s.id===link.id)
  assert.equal(s.from.floor,link.from.floor)
  assert.equal(s.to.floor,link.to.floor)
  assert.equal(s.from.paid,entry.paid)
  assert.equal(s.to.paid,entry.paid)
  same(a,s.points[0]);same(b,s.points.at(-1))
  const samples=[]
  let t=0,frames=0,prev=entry.point
  while(t<1){
    const q=api.rideFrame({s,start:entry.point,t},1/60,input)
    assert.ok(q.t>t&&q.t<=1&&!q.back&&gap(prev,q.p)<.42)
    assert.ok(++frames<2000)
    if(frames%15===0||q.done)samples.push({point:q.p.slice(),t:q.t})
    prev=q.p;t=q.t
  }
  same(prev,b)
  return {samples,frames,length:api.lengthOf(s.points)}
}

// Call after inference. Never replace the original truth array or floor code.
export function reference(row,site){
  const {truth,observations,events,counts,origin,probe}=row
  assert.equal(row.mode,'stairs')
  assert.equal(counts.elevator,0)
  assert.equal(truth.length,observations.length)
  const timeline=truth.map(r=>r?{point:r.point.slice(),floor:r.floor,paid:r.paid}:null)
  const spans=[]
  let frames=0
  for(const {kind,link,sample:end} of events){
    if(kind==='gate')continue
    assert.ok(kind==='stairs'&&link.eligible&&link.directionKnown&&!link.simulationOnly&&!link.observationOnly)
    let start=end-1
    while(start>=0&&!truth[start])start--
    assert.ok(start>=0&&start<end&&(!spans.length||start>=spans.at(-1).end))
    const entry=truth[start],exit=truth[end]
    assert.ok(valid(entry,link.from)&&valid(exit,link.to))
    assert.ok(entry.paid===exit.paid&&entry.floor!==exit.floor)
    verifyEnd(site.engine,probe,entry)
    verifyEnd(site.engine,probe,exit)
    const trip=rebuild(entry,link,site)
    frames+=trip.frames
    assert.equal(trip.samples.length,end-start)
    spans.push({start,end,link,length:trip.length})
    for(const [j,{point,t}] of trip.samples.entries()){
      const i=start+1+j
      assert.equal(observations[i].ms,i*500)
      if(i===end){
        same(point,exit.point)
        assert.equal(t,1)
      }else{
        assert.ok(!timeline[i]&&t>0&&t<1)
        timeline[i]={point,t,paid:entry.paid,floor:null,link,length:trip.length}
      }
      // Verify the original generator only. These signals are never used to
      // derive coordinates, select a model candidate or modify an output.
      same(observations[i].delta,vector(timeline[i-1].point,point))
      assert.ok(Math.abs(observations[i].pressure-1000*Math.exp((origin.point[1]-point[1])/8434.5))<1e-8)
    }
  }
  assert.equal(frames,counts.frames)
  assert.equal(spans.length,counts.stairs)
  assert.ok(timeline.every((r,i)=>r?.point.every(Number.isFinite)&&(Boolean(truth[i])===(r.floor!==null))))
  return {timeline,spans,frames}
}
