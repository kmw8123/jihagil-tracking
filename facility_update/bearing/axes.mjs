import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {Direction} from '../exit_confirm/model.mjs'
import {prior,perturb} from '../floor_bank/experiment.mjs'
import {Bearing} from './model.mjs'

const segment=(count,degrees,length=.65)=>Array.from({length:count},()=>[degrees,length])
export const series={
  axis:segment(60,45),middle:segment(60,22.5),slanted:segment(60,15),
  right:[...segment(30,0),...segment(30,90)],
  return:[...segment(30,0),...segment(30,180)],
  pause:[...segment(25,30),...segment(10,0,0),...segment(25,-30)],
  rotating:Array.from({length:60},(_,i)=>[i*3,.65])
}
export function run(){
  const table={}
  for(const [name,seq] of Object.entries(series)){
    const data=seq.map(([a,m],i)=>{
      const r=a*Math.PI/180
      return {ms:i*500,pressure:1000,delta:[m*Math.cos(r),m*Math.sin(r)]}
    })
    for(const g of ['clean','bias','noise']){
      const stats=table[name+'_'+g]={}
      for(const [k,T] of Object.entries({raw:null,previous:Direction,posterior:Bearing})){
        const runs=g==='noise'?64:1
        let all=0,hit=0,h3=0,last=0
        for(let i=0;i<runs;i++){
          const b=prior.angle_rad
          const readings=g==='clean'?data:g==='noise'?perturb(data,8201+i):data.map(({delta:[x,z]})=>({
            delta:[x*Math.cos(b)-z*Math.sin(b),x*Math.sin(b)+z*Math.cos(b)]}))
          const model=T?new T(prior):null
          let dx=0,dz=0
          for(const [idx,{delta}] of readings.entries()){
            const v=model?model.update(delta):delta
            assert.ok(Math.abs(Math.hypot(...v)-Math.hypot(...delta))<1e-9)
            dx+=v[0]-data[idx].delta[0]
            dz+=v[1]-data[idx].delta[1]
            const d=Math.hypot(dx,dz)
            all++;hit+=+(d<=5);h3+=+(d<=3)
          }
          last+=Math.hypot(dx,dz)
        }
        stats[k]={runs,all,hit,h3,endMeanM:+(last/runs).toFixed(4)}
      }
    }
  }
  return {synthetic:true,map:false,table}
}
if(process.argv.includes('--axes')){
  const r=run()
  writeFileSync(new URL('axes.json',import.meta.url),JSON.stringify(r,null,2)+'\n',{flag:'wx'})
  for(const [k,x] of Object.entries(r.table))console.log(k,...Object.values(x).map(a=>a.endMeanM))
}
