// Reuse the trusted PC QA harness through its movement functions only. The
// planner and private IPC block that follow them are not part of this pass.
import {readFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {resolve} from 'node:path'
const harness = readFileSync(new URL('../station_passages/pc.mjs',import.meta.url),'utf8')
const section = harness.split(/try \{\r?\n  const graph = createStationGraph\(/)
if (section.length !== 2 || !section[0].includes('function trace(')) throw Error('Check QA harness')
const probe = section[0] + `
  export const mask = [], diagnostics={neither:{},one:{}}
  // Audit the first failed predicate, without converting a mismatch to a wall.
  // Same app-local XYZ as trace(), prior to the projection into local EN metres.
  function detail(f,points,spacing=.10) {
    let pose=mover.reset(points[0],f), state=zone(f,points[0])
    if(pose.blocked)return 'reset_blocked'
    if(!pose.grounded)return 'reset_ungrounded'
    if(flat(pose.point,points[0])>.04)return 'reset_offset'
    for(let i=1;i<points.length;i++) {
      const a=points[i-1], b=points[i], n=Math.max(1,Math.ceil(flat(a,b)/spacing))
      for(let j=1;j<=n;j++){
        const q=lerp(a,b,j/n), p=pose.point
        pose=mover.move(p,{x:q[0]-p[0],z:q[2]-p[2]},f)
        if(!pose.grounded)return 'move_ungrounded'
        if(flat(pose.point,q)>.04)return pose.blocked?'move_offset_blocked':'move_offset'
        if(Math.abs(pose.point[1]-q[1])>.4)return 'move_height'
        const next=step(state,f,p,pose.point,lanes)
        if(!next || next.gateId)return 'fare_step'
        state=next.zone
      }
    }
    return state===zone(f,points.at(-1))?'ok':'fare_finish'
  }
  function inset(points) {
    const p=points.slice()
    let d=.25
    while(p.length>1) {
      const s=flat(p[0],p[1])
      if(s>d) return [lerp(p[0],p[1],d/s),...p.slice(1)]
      d-=s
      p.shift()
    }
    return null
  }
  try {
    for (const item of map.walk_segments) {
      const p=item.path_xyz, floor=item.floor
      if (!plain(floor,p)) continue
      const ways=[p,[...p].reverse()]
      const ok=ways.map(q=>trace(floor,q))
      mask.push(ok)
      const group=diagnostics[ok.some(Boolean)?'one':'neither']
      for (let j=0;j<2;j++) {
        if(ok[j])continue
        const q=ways[j], reason=detail(floor,q)
        if(reason==='ok')throw Error('Nonrepeatable movement')
        const row=group[reason]??={n:0, finer:0, inset_tests:0, inset:0}
        row.n++
        row.finer+=Number(detail(floor,q,.05)==='ok')
        const shorter=inset(q)
        if(shorter) {
          row.inset_tests++
          row.inset+=Number(trace(floor,shorter))
        }
      }
    }
  } finally {nav.dispose()}
`
const {mask,diagnostics} = await import('data:text/javascript;base64,'+Buffer.from(probe).toString('base64'))
const {compileStation,gap} = await import(pathToFileURL(resolve('src/domain/interchange.ts')))
const station = compileStation(JSON.parse(readFileSync('src/data/ddp.json','utf8')))
function check(from, points) {
  let pose = station.pose(from)
  for (let i=1; i<points.length; i++) {
    const a=points[i-1], b=points[i], n=Math.max(1,Math.ceil(gap(a,b)/.1))
    for (let j=1; j<=n; j++) {
      const q = a.map((v,k) => v+(b[k]-v)*j/n)
      pose = station.walk(pose,q[0]-pose.p[0],q[2]-pose.p[2])
      if (!pose || pose.paid!==from.paid || pose.floor!==from.floor ||
          pose.crossings!==0 || gap(pose.p,q)>1e-6) return false
    }
  }
  return true
}
const ddp = station.spans.filter(s=>s.link.kind==='walk').map(s=>{
  if (s.link.outdoorGrade || s.from.paid!==s.to.paid || s.points.length!==2+(s.link.via?.length??0))
    throw Error('Recheck DDP graph')
  return [check(s.from,s.points),!s.link.oneWay && check(s.to,[...s.points].reverse())]
})
process.stdout.write(JSON.stringify({gangnam:mask,ddp,diagnostics}))
