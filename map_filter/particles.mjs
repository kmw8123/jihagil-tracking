// Static map + causal horizontal motion only. A candidate state is never a display update.
const finite=Number.isFinite
const clip=(x,lo,hi)=>Math.max(lo,Math.min(hi,x))
const wrap=x=>Math.atan2(Math.sin(x),Math.cos(x))
const check=(ok,why)=>{if(!ok)throw RangeError(why)}
const group=s=>JSON.stringify([s.level,s.paid,!!s.transferred])
function position(s){
 check(s&&s.point?.length===3&&s.point.every(finite)&&Number.isInteger(s.level)&&
   Number.isInteger(s.cell)&&s.cell>=0,'Invalid map state')
 return s
}
export function randomSource(seed){
 check(Number.isInteger(seed)&&seed>=0&&seed<=4294967295,'Seed')
 let word=seed>>>0
 return ()=>{
   word=(word+0x6D2B79F5)>>>0
   let t=Math.imul(word^(word>>>15),1|word)
   t^=t+Math.imul(t^(t>>>7),61|t)
   return ((t^(t>>>14))>>>0)/4294967296
 }
}
function normal(random){
 return Math.sqrt(-2*Math.log(1-random()))*Math.cos(2*Math.PI*random())
}
export function systematic(weights,random){
 check(weights.length&&weights.every(w=>finite(w)&&w>=0),'Weights')
 const total=weights.reduce((a,b)=>a+b,0)
 check(finite(total)&&total>0,'Empty distribution')
 const step=total/weights.length,offset=step*random()
 let j=0,c=weights[0]
 const indices=[]
 for(let k=0;k<weights.length;k++){
    const pick=offset+k*step
    while(j+1<weights.length&&pick>=c)c+=weights[++j]
    indices.push(j)
 }
 return indices
}
function representative(bank,visible){
 const groups=new Map()
 for(const p of bank){
   const key=group(p.state)
   const g=groups.get(key)??{sum:0,x:0,z:0,items:[]}
   g.sum+=p.weight;g.x+=p.weight*p.state.point[0];g.z+=p.weight*p.state.point[2]
   g.items.push(p);groups.set(key,g)
 }
 let modal=null
 for(const g of groups.values())if(!modal||modal.sum<g.sum)modal=g
 const x=modal.x/modal.sum,z=modal.z/modal.sum
 let best=Infinity,state
 for(const p of modal.items){
   const [u,,v]=p.state.point
   const gap=Math.hypot(u-visible.point[0],v-visible.point[2])
   const score=Math.min(4,Math.hypot(u-x,v-z))+.15*Math.min(4,gap)-.32*Math.log(Math.max(p.weight,1e-30))
   if(score<best){best=score;state=p.state}
 }
 return {state,mass:modal.sum}
}

export class ParticleTracker{
 constructor(adapter,{seed=20261226,resample=true}={}){
    for(const k of ['start','advance','display'])check(typeof adapter[k]==='function','Map adapter')
    this.adapter=adapter
    this.random=randomSource(seed)
    this.current=position(adapter.start())
    this.last=0;this.broken=false;this.angle=null;this.resample=resample
    this.bank=Array.from({length:96},(_,i)=>({
      state:this.current,scale:i%12===0?1:clip(1+.16*normal(this.random),.62,1.38),
      bias:i%12===0?0:clip(.04*normal(this.random),-.14,.14),weight:1/96
    }))
    this.ess=96;this.mass=1;this.refreshes=0
 }
 fail(){
    this.broken=true
    return {available:false,events:[],reason:'anchor-required'}
 }
 push(ms,dx,dz){
    check(finite(ms)&&ms>this.last,'Clock')
    const dt=ms-this.last;this.last=ms
    if(this.broken||dt!==250||!finite(dx)||!finite(dz))return this.fail()
    const d=Math.hypot(dx,dz)
    if(d>.750001)return this.fail()
    let goal=this.current
    if(d>1e-8){
       const angle=Math.atan2(dz,dx)
       const spin=this.angle===null?0:Math.abs(wrap(angle-this.angle))
       this.angle=angle
       let sum=0
       const bank=this.bank.map(p=>{
          const length=Math.min(.75,p.scale*d)
          const theta=angle+p.bias,u=Math.cos(theta)*length,v=Math.sin(theta)*length
          const s=position(this.adapter.advance(p.state,u,v,this.random))
          const a=s.point[0]-p.state.point[0],b=s.point[2]-p.state.point[2]
          const actual=Math.hypot(a,b)
          const err=actual>1e-7?wrap(Math.atan2(b,a)-theta):0
          const clipped=Math.min(1,Math.abs(length-actual)/Math.max(.03,length))
          // Robust direction loss, collision loss and weak prior on stride scale.
          const cost=d*((spin>.20?.58:1)*Math.min(5.5,(err/.55)**2)+
             5*clipped*clipped+.09*((p.scale-1)/.22)**2)
          const weight=p.weight*Math.exp(-cost)
          const bias=clip(p.bias+((Math.abs(err)<.62&&spin<.18)?.09*err:0),-.55,.55)
          sum+=weight
          return {state:s,bias,scale:p.scale,weight}
       })
       if(!(sum>0&&finite(sum)))return this.fail()
       let sq=0
       for(const p of bank){p.weight/=sum;sq+=p.weight*p.weight}
       this.ess=1/sq
       const chosen=representative(bank,this.current)
       goal=chosen.state;this.mass=chosen.mass
       if(this.resample&&this.ess<bank.length/2){
          const source=systematic(bank.map(p=>p.weight),this.random)
          this.bank=source.map(i=>{
             const p=bank[i]
             return {state:p.state,weight:1/bank.length,
                scale:clip(p.scale+.025*normal(this.random),.62,1.38),
                bias:clip(p.bias+.012*normal(this.random),-.55,.55)}
          })
          this.refreshes++
       }else this.bank=bank
    }
    const result=this.adapter.display(this.current,goal,dx,dz,ms)
    if(!result||result.available===false)return this.fail()
    this.current=position(result)
    return {...result,available:true,point:Array.from(result.point),ess:this.ess,
      groupMass:this.mass,refreshes:this.refreshes}
 }
}
