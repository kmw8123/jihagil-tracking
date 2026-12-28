import {recovered,source} from '../stair_recovery/model.mjs'

export function sequence(saved,history,count){
  const tail=history.at(-1)
  if(!tail)return []
  const prev=[...saved,tail]
  if(prev.length<=history.length)return []
  const slices=[]
  for(let n=Math.max(3,history.length+1);n<=6&&n<=prev.length;n++){
    const rows=prev.slice(-n),p=rows[0].before.beam[0]
    if(!p)continue
    if(rows.some(({s,before,raw},j)=>before.events!==count||raw.event||
      !Number.isFinite(s.pressure)||s.pressure<=250||s.pressure>=1150||
      s.ms!==tail.s.ms-(n-j-1)*500||before.clock!==s.ms-500||
      !raw.pending&&(raw.floor!==p.level||raw.paid!==(p.w.paid>=0))))continue
    slices.push(rows)
  }
  return slices
}

export function memory(input){
  const f=recovered(input),recover=f.recover
  f.recover=function(){
    const count=this.stats.multi
    const result=recover.call(this)
    if(result||this.stats.multi!==count||this.v.wait.length||this.t.beam.length)return result
    const opts=sequence(this.saved,this.history,this.t.events).map(h=>source(h,input)).filter(Boolean)
    if(!opts.length||opts.some(x=>x.l.directionId!==opts[0].l.directionId))return
    const {t,r,d}=opts[0]
    this.t=t
    this.interventions.push(d)
    return r
  }
  return f
}
