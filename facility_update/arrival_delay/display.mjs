import {distance,dot,norm,vector} from '../surface.mjs'
import {withStairs} from '../approach_graph/measure.mjs'
import {prior} from '../floor_bank/experiment.mjs'

// A second output channel only. No change to mode 2, its transitions,
// posterior, event order, or the map. The selected candidate must have
// already reached an actual registered receiving node.
export function evidence(beam,history,height,delta){
  const top=beam[0],d=norm(delta)
  if(!top||!Number.isFinite(height)||d<.05)return
  const arrived=beam.find(p=>p.arrival?.kind==='stairs'&&!p.lift&&!p.cross&&!p.queue.length)
  if(!arrived)return
  const l=arrived.arrival,dir=l.directionId
  if(!l.eligible||!l.directionKnown||l.observationOnly||l.simulationOnly||
     l.to.floor!==arrived.floor||l.to.paid!==arrived.paid||l.from.paid!==l.to.paid)return
  const end=l.to.point,sign=Math.sign(end[1]-l.from.point[1])
  const axis=vector(l.from.point,end),length=norm(axis)
  if(!sign||length<.15||Math.abs(height-end[1])>.25)return
  const past=history.filter(r=>r.direction===dir&&r.aligned)
  if(past.length<2||past.at(-1).s<=past[0].s||(height-past[0].height)*sign<.30)return
  const out=arrived.arc?.kind==='walk'&&arrived.arc.a.floor===l.to.floor&&
    arrived.arc.a.paid===l.to.paid&&distance(arrived.point,end)>.15&&
    dot(arrived.arc.axis,delta)/d>=.85
  const into=!!arrived.node&&distance(arrived.point,end)<1e-6&&
    dot(axis,delta)/(length*d)>=.85&&(height-history.at(-1).height)*sign>-.10
  if(!out&&!into)return
  let total=0,support=0,beyond=0
  for(const p of beam){
    const w=Math.exp(-p.cost)
    total+=w
    if(p.lift||p.cross||p.paid!==l.to.paid||p.key!==arrived.key||p.queue.length)continue
    if(p.arrival?.directionId===dir&&p.floor===l.to.floor&&distance(p.point,arrived.point)<=1){
      support+=w
      beyond+=w
    }else if(p.arc?.kind==='stairs'&&p.arc.link.directionId===dir&&distance(end,p.point)<.30){
      support+=w
    }
  }
  if(!(total>0)||support<.80*total||beyond<.25*total)return
  const departure=!!out&&beyond>=.8*total
  // A step that is directionally incompatible with BOTH continuing and
  // reversing along the stair provides fresh evidence for an exit.
  const lateral=Math.abs(dot(axis,delta))/(length*d)<Math.cos(3*prior.angle_rad)
  const before=history.at(-1).height
  const flat=Math.abs(height-end[1])<=.18&&Math.abs(before-end[1])<=.18&&Math.abs(height-before)<=.15
  const turn=departure&&lateral&&d>=.3
  return {l,point:arrived.point.slice(),departure,turn,level:turn||departure&&flat&&d>=.3}
}

// A provisional cue expires. Do not hide contradictory poses, and do not
// emit the later identical confirmation a second time.
export function display(state,raw,proof,condition){
  if(state.open&&raw.ms-state.open.ms>5000)state.open=null
  if(raw.event){
    const duplicate=raw.event.directionId===state.open?.direction
    state.open=null
    return duplicate?{...raw,event:null}:raw
  }
  if(!raw.pending||!proof||condition&&!proof[condition]&&!state.open)return raw
  const {l,point}=proof
  if(state.open&&state.open.direction!==l.directionId)return raw
  const event=state.open?null:l
  state.open??={direction:l.directionId,ms:raw.ms}
  return {ms:raw.ms,pending:false,event,point:point.slice(),floor:l.to.floor,paid:l.to.paid,flight:null}
}

// Safety comparator only: block a *new* stationary announcement until a
// physically valid departure is seen. A real passenger resting after the
// stairs can lose a correct announcement. Measure that cost separately.
export function deferStationary(state,r,best,d,h){
  const m=norm(d)
  if(r.event){
    if(m<.05&&r.event.kind==='stairs')state.hold={l:r.event,ms:r.ms}
    else state.hold=null
  }
  if(!state.hold||r.pending)return r
  const {l,ms}=state.hold
  if(r.floor!==l.to.floor||r.paid!==l.to.paid){
    state.hold=null
    return r
  }
  if(m>=.15&&best?.arc?.kind==='walk'&&dot(best.arc.axis,d)>=.85*m&&
    distance(r.point,l.to.point)>.15&&Math.abs(h-l.to.point[1])<=.25){
    state.hold=null
    return {...r,event:r.ms-ms<=5000?l:null}
  }
  return {pending:true,ms:r.ms,event:null}
}

export function reader({graph,origin}){
  return {filter:withStairs({graph,origin,prior}),history:[],fast:{},exit:{},turn:{},level:{},quiet:{}}
}
export function copy(reader){
  const t=reader.filter
  const filter=Object.assign(Object.create(Object.getPrototypeOf(t)),t,
    {h:t.h.slice(),beam:t.beam.map(p=>({...p,queue:p.queue.slice()}))})
  const side=s=>({open:s.open?{...s.open}:null})
  return {filter,history:reader.history.slice(),fast:side(reader.fast),exit:side(reader.exit),
    turn:side(reader.turn),level:side(reader.level),quiet:{...reader.quiet}}
}
export function step(reader,{ms,delta,pressure}){
  const {filter,history}=reader
  const raw=filter.step({ms,delta:delta.slice(),pressure})
  const h=filter.h.at(-1),p=filter.beam[0]
  const proof=evidence(filter.beam,history,h,delta)
  history.push({height:h,direction:p?.arc?.kind==='stairs'?p.arc.link.directionId:null,
    s:p?.s,aligned:!!p?.arc?.axis&&norm(delta)>.05&&dot(delta,p.arc.axis)/norm(delta)>=.85})
  if(history.length>5)history.shift()
  const turn=display(reader.turn,raw,proof,'turn')
  return {raw,fast:display(reader.fast,raw,proof,null),exit:display(reader.exit,raw,proof,'departure'),
    turn,level:display(reader.level,raw,proof,'level'),quiet:deferStationary(reader.quiet,turn,p,delta,h)}
}
