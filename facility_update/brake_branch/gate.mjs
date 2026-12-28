// A gate for horizontal hypotheses, never an arrival or a graph mutation.
import {support,choose} from '../lift_reserve/model.mjs'

const direction=e=>Math.sign(e.b.point[1]-e.a.point[1])
const key=({p,e})=>JSON.stringify([p.key,e.link.directionId])

// Input only from the live beam before starting a reserve candidate. The
// caller keeps its beam copy until the reserve is discharged or discarded.
export function register(graph,beam,heading,currentHeight){
  const blank={list:[],total:0,permits:{}}
  if(!Number.isFinite(currentHeight)||heading.length!==2||!heading.every(Number.isFinite)||
     !beam.length||beam.some(p=>!Number.isFinite(p.cost)||typeof p.key!=='string'))return blank
  const {list,total}=support(graph,beam,heading,false,currentHeight)
  if(!Number.isFinite(total)||total<=0)return blank
  const permits={}
  for(const sign of [-1,1]){
    const matches=list.filter(({e})=>direction(e)===sign)
    if(new Set(matches.map(key)).size!==1)continue
    if(matches.reduce((sum,{p})=>sum+Math.exp(-p.cost),0)<.80*total)continue
    permits[sign]=key(matches[0])
  }
  return {list,total,permits}
}

// Independent exit compatibility diagnostic. Never authorises a correction
// to an earlier tick and never emits a floor.
export function exitCompatible(reserve,sign,pairedToken,heights,delta,graph){
  if(![-1,1].includes(sign)||typeof pairedToken!=='string'||
      !pairedToken||reserve.permits[sign]!==pairedToken||
      heights.length<4||!heights.every(Number.isFinite)||
      delta.length!==2||!delta.every(Number.isFinite)||Math.hypot(...delta)>1.500001)return false
  const stable=heights.slice(-4)
  if(Math.max(...stable)-Math.min(...stable)>=.48||Math.abs(stable[0]-stable[3])>=.30)return false
  const item=choose(reserve,heights,delta,graph)
  return !!item&&direction(item.e)===sign&&key(item)===pairedToken
}
