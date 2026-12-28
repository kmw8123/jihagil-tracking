import {Consensus} from './model.mjs'
import {advance,distance,vector,norm,dot,turn} from '../surface.mjs'

const rotate=([x,y],a)=>[x*Math.cos(a)-y*Math.sin(a),y*Math.cos(a)+x*Math.sin(a)]
const angle=(v,w)=>Math.atan2(turn(v,w),dot(v,w))
const bank=l=>l.bankId??l.physicalId

// Look for a previous stop and restart in the already observed history.
// The pause is only supporting evidence. It never implies a paid crossing.
export class PauseAware extends Consensus{
  gate(){
    const prior=super.gate()
    if(prior||this.vertical||this.moves.length<6)return prior
    const ms=this.moves
    const j=ms.findLastIndex(m=>norm(m.v)<.05)
    if(j<2||ms.length-j<3||ms.length-j>10||norm(ms[j-1].v)>=.05)return null
    let i=j-1
    while(i>0&&norm(ms[i-1].v)<.05)i--
    const pause=ms[j].point,net=vector(this.origin.point,pause)
    if(i===0||norm(net)<.4)return null
    const inbound=ms.slice(Math.max(0,i-5),i)
    const run=inbound.reduce((a,m)=>a+norm(m.v),0)
    if(run<.4)return null
    const arrival=inbound.reduce(([x,y],m)=>[x+m.v[0],y+m.v[1]],[0,0])
    const outbound=ms.slice(j+1)
    const travel=outbound.reduce((a,m)=>a+norm(m.v),0)
    if(travel<1.2||travel>4||norm(arrival)<.9*run)return null
    const choices=new Map()
    for(const link of this.pool(true)){
      const axis=link.from.axis
      if(!link.eligible||!axis)continue
      const target=vector(this.origin.point,link.center)
      if(Math.abs(norm(target)-norm(net))>.85+.18*norm(net))continue
      const theta=angle(net,target)
      if(Math.abs(theta)>.65)continue
      const along=rotate(arrival,theta)
      if(dot(along,axis)<.90*run)continue
      const before=advance(this.origin.point,rotate(net,theta))
      const gap=dot(vector(before,link.center),axis)
      if(gap<-.02||gap>1.25)continue
      let point=this.origin.point
      const trail=ms.map(m=>point=advance(point,rotate(m.v,theta)))
      const margin=dot(vector(link.center,point),axis)
      if(margin<.6||dot(vector(before,point),axis)<.6*travel)continue
      const test=this.probe(this.origin,trail)
      if(!test||test.crossings!==1||test.paid!==link.to.paid||test.hits?.length!==1)continue
      const hit=test.hits[0]
      if(!hit.bankId||hit.bankId!==bank(link)||hit.index<=j)continue
      const cost=(theta/this.prior.angle_rad)**2+(angle(along,axis)/.25)**2+(gap/.75)**2
      const old=choices.get(hit.bankId)
      if(!old||old.cost>cost)choices.set(hit.bankId,{link,theta,factor:1,point:test.point,cost})
    }
    if(!choices.size)return null
    const a=[...choices.values()].sort((a,b)=>a.cost-b.cost)
    const wt=o=>Math.exp(-o.cost/2)
    const weight=wt(a[0])/(Math.exp(-4.5)+a.reduce((s,r)=>s+wt(r),0))
    return {...a[0],weight}
  }
}
