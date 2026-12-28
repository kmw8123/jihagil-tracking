import {validateExit} from '../consensus/landing.mjs'
import {distance,vector} from '../surface.mjs'
import {flatEdge,lane,assemble,side} from './model.mjs'
import {splitTransfer} from '../transit_graph_audit/grid.mjs'

export const rides=r=>+!!r.entryLift+ +!!r.lift+ +!!r.bridgeLift+(r.publicLifts?.length??0)+(r.paidLifts?.length??0)
export function modeAllowed(r,mode){
  return mode==='elevator'||mode==='normal'&&!rides(r)
}
function gate(ctx,nav){
  return ctx.gates.find(t=>!t.l.from.paid&&t.l.bankIndex===nav.bank&&t.i===nav.before&&t.j===nav.after)
}
function fits(ctx,s,w){
  return s.floor===ctx.label(w.i)&&s.paid===(w.paid>=0)&&distance(s.point,w.point)<1e-5&&
    Math.abs(s.point[1]-w.point[1])<1e-5
}
const stop=reason=>({arrived:false,reason})
export function play(ctx,nav,mode,path,api){
  const {g}=ctx,r=nav.route
  if(!modeAllowed(r,mode)||mode==='normal'&&(nav.lift||nav.entryLift||nav.bridgeLift||
      nav.paidLifts.length||nav.publicLifts.length))return stop('normalLift')
  if(path?.length<2||path?.[0]!==nav.begin.i||path.at(-1)!==nav.goal||nav.begin.paid>=0)return stop('endpoints')
  const bank=gate(ctx,nav),failure=new Set()
  if(!bank)failure.add('unregisteredGate')
  let w=nav.begin,ride=0,entered=0,transfer=0,frames=0,levelChange=0,gateOK=false
  let stepBase=w.point[1]
  for(const i of path.slice(1)){
    const prev=w,l=nav.activeLift(w)
    if(l&&w.i===l.upper&&i===l.lower){
      if(mode!=='elevator')return stop('normalLift')
      w=nav.board(w)
      if(!w.ride)return stop('boarding')
      const target=Math.ceil(30*(3+api.cabinSeconds(nav.liftInfo(w))))
      let n=0
      while(w.ride){
        const p=w.point
        w=nav.rideTick(w,1/30)
        if(++n>target+1||Math.hypot(...w.point.map((a,k)=>a-p[k]))>=.42)return stop('cabin')
      }
      if(n<Math.max(150,target-1)||prev.paid!==w.paid)return stop('landing')
      const candidates=ctx.lifts.filter(l=>fits(ctx,l.from,prev)&&fits(ctx,l.to,w))
      if(candidates.length!==1||!validateExit(ctx.probe,candidates[0],[]))failure.add('unmatchedLift')
      ride++;frames+=n;stepBase=w.point[1]
    }else{
      const v=vector(w.point,g.xyz(i)),d=Math.hypot(...v)
      if(Math.abs(d-g.pitch)>.00001)return stop('nonAdjacent')
      w=nav.advance(w,...v,d)
      const rise=Math.abs(w.point[1]-prev.point[1])
      if(mode==='elevator'&&rise>.06501)return stop('stepFreeRise')
      if(g.manualRun?.[i])failure.add('manual')
      if(splitTransfer(g.data.transfer,prev.point,w.point))failure.add('conditional')
      if(ctx.layer(i)!==ctx.layer(prev.i))levelChange++
      if(w.paid!==prev.paid){
        if(prev.paid>=0||w.paid!==nav.bank||!r.gates.includes(w.paid))return stop('fare')
        if(Math.abs(api.offset(w.point,g.data.gates[nav.bank])[1])>=.5)return stop('clearance')
        const hit=ctx.probe({point:prev.point,paid:false,floor:ctx.label(prev.i)},[w.point])
        gateOK=!!bank&&hit?.hits.length===1&&hit.hits[0].bankId===bank.l.bankId&&hit.paid===true
        if(!gateOK)failure.add('uncertainGate')
        if(ctx.layer(i)!==ctx.layer(prev.i)||rise>.06501)failure.add('gateSurface')
        entered++;stepBase=w.point[1]
      }else if(mode==='elevator'){
        if(ctx.layer(i)!==ctx.layer(prev.i))failure.add('liftWalkLevel')
        else if(!flatEdge(ctx,prev.i,i))failure.add('liftWalkEdge')
        if(Math.abs(w.point[1]-stepBase)>.30001)failure.add('liftWalkBand')
      }
      if(!prev.transferred&&w.transferred)transfer++
      if(prev.transferred&&!w.transferred)failure.add('returnTransfer')
    }
    if(w.i!==i||distance(w.point,g.xyz(i))>.0001||Math.abs(w.point[1]-g.xyz(i)[1])>.0001)return stop('blocked')
    if(mode==='elevator'&&ctx.zone(i)!==(w.paid>=0))failure.add('liftWalkFare')
  }
  if(!w.arrived||w.i!==nav.goal||w.paid!==nav.bank||entered!==1||transfer!==Number(nav.needsTransfer)||ride!==rides(r))
    return stop('arrival')
  return {arrived:true,gateOK,ride,frames,levelChange,transfer,steps:path.length-1,failure}
}

export function normalPlans(ctx,starts,goals){
  const memo=new Map()
  const read=(graph,cell,paid)=>{
    const name=[graph===ctx.initial,cell,paid].join('/')
    if(!memo.has(name))memo.set(name,side(ctx,cell,paid,paid?goals:starts,graph))
    return memo.get(name)
  }
  return (nav,api,graph)=>{
    if(rides(nav.route))return stop('normalLift')
    if(!gate(ctx,nav))return stop('gate')
    if(nav.needsTransfer)return stop('transfer')
    const cross=lane(nav)
    if(!cross)return stop('lane')
    const pre=read(graph,nav.before,false).get(nav.begin.i)
    const post=read(graph,nav.after,true).get(nav.goal)
    if(!pre||!post)return {...stop(!pre&&!post?'both':!pre?'before':'after'),pre:!!pre,post:!!post}
    const combo=assemble(pre,cross,post)
    if(!combo)return {...stop('overlap'),pre:true,post:true}
    const replay=play(ctx,nav,'normal',combo.path,api)
    if(!replay.arrived)return {...replay,pre:true,post:true}
    if(replay.failure.size)return {...stop('boundary'),pre:true,post:true}
    return {arrived:true,...combo}
  }
}
