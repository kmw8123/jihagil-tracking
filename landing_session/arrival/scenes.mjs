// Generator and labels live outside the detector. All times use integer 40 Hz ticks.
export const names=['through','straight','left','right','biased','halfBack','nearBack']
export const distance=(p,q)=>Math.hypot(p[0]-q[0],p[2]-q[2])

// Require a returnable, level extension of a real floor, in the same fare zone.
function extend(cfg,end,angle,n){
  const [x,z]=[Math.cos(angle),Math.sin(angle)]
  const line=[end.point.slice()]
  function check(start,sign){
    let local
    try{local=cfg.open({...end,point:start.slice()})}catch{return false}
    let a=local.point.slice()
    if(distance(a,start)>.025||Math.abs(a[1]-start[1])>.15||local.paid()!==end.paid)return false
    for(let j=1;j<=n;j++){
      const i=sign===1?j:n-j
      const b=[end.point[0]+.1*x*i,a[1],end.point[2]+.1*z*i]
      const q=local.walk(a.slice(),b.slice(),end.floor)
      if(!q||distance(q,b)>.015||Math.abs(q[1]-end.point[1])>.2||
          Math.abs(q[1]-a[1])>.15||local.paid()!==end.paid)return false
      if(sign===1)line.push(q.slice())
      a=q
    }
    return true
  }
  return check(line[0],1)&&check(line.at(-1),-1)?line:null
}

export function scene(cfg,link,name){
  const a=link.from.point,b=link.to.point,dy=b[1]-a[1],run=distance(a,b)
  const heading=Math.atan2(b[2]-a[2],b[0]-a[0])
  const approach=name==='through',biased=name==='biased'
  const back=name.endsWith('Back'),fraction=name==='halfBack'?.5:back?.9:1
  const turn=name==='left'?-Math.PI/2:name==='right'?Math.PI/2:back?Math.PI:0
  const walkout=['straight','through','left','right'].includes(name)
  const prefix=approach?extend(cfg,link.from,heading+Math.PI,24):[a]
  if(!prefix)return {excluded:'approach'}
  const line=walkout?extend(cfg,link.to,heading+turn,36):[b]
  if(!line)return {excluded:'exit'}
  const start={...link.from,point:prefix.at(-1)}
  const first=160,begin=first+(approach?80:0)
  const ticks=Math.max(200,Math.ceil(run*fraction/.6*2)*20)
  const finish=begin+ticks,turnStart=finish+(back?140:0)
  const out=turnStart+(turn?20:0),last=out+(back?ticks:walkout?120:0)
  const events=[]
  for(let i=1;i<=(last+200)/4;i++){
    const rows=[]
    for(let j=i*4-3;j<=i*4;j++){
      const t=j/40,ns=j*25e6
      const passed=Math.min(1,Math.max(0,(j-begin)/ticks))
      const returned=back?Math.min(1,Math.max(0,(j-out)/ticks)):0
      const f=(passed-returned)*fraction
      const alpha=Math.min(1,Math.max(0,(j-turnStart)/20))
      const omega=j>turnStart&&j<=out?-turn*2:0
      const walking=j>first&&j<finish||j>out&&j<last
      const phase=j<=begin?1.9*t:j<=finish||back?1.6*t:1.9*t
      const z=9.81+(walking?1.6*Math.sin(2*Math.PI*phase):0)
      const h=f*dy+(biased?.15*f+.055*Math.sin(t*1.4):0)
      const p=1e5*Math.exp(-h/8434.5)
      for(const [id,v] of [['acc',[0,0,z]],['gyro',[0,0,omega]],
        ['rotation',[0,0,-Math.sin(turn*alpha/2),Math.cos(turn*alpha/2)]],['baro',[p]]])
        rows.push([ns,ns,id,v])
    }
    events.push({token:1,kind:'batch',untilNs:i*1e8,rows})
  }
  const label=ms=>{
    if(back||ms<finish*25)return null
    const idx=Math.min(line.length-1,Math.max(0,Math.round((ms/25-out)*.3)))
    return {point:line[idx],floor:link.to.floor}
  }
  return {back,start,label,finish:finish*25,input:{heading:heading+(biased?Math.PI/90:0),events}}
}

export function evaluate(s,output){
  const scores={n:1,hit:0,three:0,wrong:0,early:0,miss:0,poor:0,late:0,arrival:0,stamps:0,missed:0,wrongFloor:0,within3:0,within5:0,rescued:0}
  const commits=output.filter(o=>o.transition)
  scores.rescued=Number(commits.some(o=>o.recoveredEnd))
  scores.arrival=Number(commits.length>0)
  if(s.back){scores.wrong=scores.arrival;return scores}
  const byTime=new Map(output.map(o=>[o.ms,o]))
  const last=s.input.events.at(-1).untilNs/1e6-500
  const end=s.label(last)
  scores.early=Number(commits.some(o=>o.ms<s.finish))
  scores.wrong=Number(commits.length>1||commits.some(o=>o.floor!==end.floor||o.transition!=='stairs'))
  for(let ms=s.finish;ms<=last;ms+=500){
    const truth=s.label(ms),o=byTime.get(ms)
    scores.stamps++
    if(o?.status!=='mapped'){scores.missed++;continue}
    if(o.floor!==truth.floor){scores.wrongFloor++;continue}
    const d=distance(o.point,truth.point)
    if(d<=3)scores.within3++
    if(d<=5)scores.within5++
  }
  const o=byTime.get(last)
  if(o?.status!=='mapped')scores.miss=1
  else if(o.floor===end.floor&&scores.arrival&&!scores.wrong&&!scores.early){
    const d=distance(o.point,end.point)
    scores.hit=Number(d<=5)
    scores.three=Number(d<=3)
    scores.poor=Number(d>5)
  }
  scores.late=Number(commits.some(o=>o.ms>s.finish+2000))
  return scores
}
