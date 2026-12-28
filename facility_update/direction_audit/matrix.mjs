import assert from 'node:assert/strict'
import {writeFileSync,readFileSync,existsSync} from 'node:fs'
import {sum,read} from './run.mjs'

const cities={ddp:'동대문역사문화공원',wangsimni:'왕십리'}
export function matrix(shards){
  const map=new Map()
  for(const b of shards)for(const [key,r] of Object.entries(b.groups)){
    for(const kind of ['centre','side'])for(const arm of ['before','after']){
      for(const [id,q] of Object.entries(r[kind][arm].devices)){
        const name=key+'_'+id
        const x=map.get(name)??{key,id,way:q.way,first:q.first,centre:{},side:{}}
        assert.equal(x.first,q.first)
        assert.equal(x.way,q.way)
        sum(x[kind][arm]??={},q.total)
        map.set(name,x)
      }
    }
  }
  return [...map.values()]
}
export function report(s){
  const out=['# 계단·승강기 방향별 인식 누락 원인','',
    '두 역의 앱 3D 동선에서 수집한 합성 결과다. 표에서 v 번호는 역과 수단별로 앱 동선을 순서대로 읽다가 처음 접한 시설 방향에 붙인 실험 번호다. 실제 역의 계단 번호와 무관하다. 새 방향은 앞 16개 순번에서 지나지 않은 방향을 뜻한다. 같은 지점의 반복 통과도 분모에 남겨 뒀다.','',
    '각 조건의 알림은 실제 앱 도착 시점부터 5초 안에 올바른 시설과 방향을 한 번 알린 횟수다. 진입 전 소진은 계단·승강기에 들어가기 전 이미 위치 후보가 전부 사라진 횟수다. 나머지 실패는 진입 순간에는 후보가 있었으나 제때 알리지 못한 횟수다. 진입 전 소진은 해당 시설의 결함을 뜻하지 않는다.','']
  const ordered=['ddp_stairs','ddp_elevator','wangsimni_stairs','wangsimni_elevator']
  for(const group of ordered){
    const [site,mode]=group.split('_')
    out.push('## '+cities[site]+' '+(mode==='stairs'?'계단':'승강기'),'',
      '| 실험 번호 | 방향 | 표본 | 통과 수 | 중앙 알림 기존 → 변경 | 측면 알림 기존 → 변경 | 변경 후 진입 전 소진 중앙 / 측면 | 변경 후 나머지 실패 중앙 / 측면 |',
      '|---|---|---|---:|---:|---:|---:|---:|')
    for(const row of s.filter(x=>x.key===group).sort((a,b)=>Number(a.id.slice(1))-Number(b.id.slice(1)))){
      const a=row.centre,b=row.side,n=a.before.rides
      const missed=q=>n-q.after.onTime-q.after.priorLoss
      for(const x of [a,b]){
        assert.equal(x.before.rides,n)
        assert.equal(x.after.rides,n)
        assert.ok(missed(x)>=0)
      }
      out.push('| '+[row.id,row.way==='up'?'상승':'하강',row.first>=16?'새 방향':'기존',n,
        a.before.onTime+' → '+a.after.onTime,b.before.onTime+' → '+b.after.onTime,
        a.after.priorLoss+' / '+b.after.priorLoss,missed(a)+' / '+missed(b)].join(' | ')+' |')
    }
    out.push('')
  }
  return out.join('\n')
}
if(process.argv.includes('--matrix')){
  const s=matrix(Array.from({length:6},(_,i)=>read('batch'+i+'.json')))
  const dest=new URL('DIRECTIONS.md',import.meta.url),content=report(s)
  if(existsSync(dest))assert.equal(content,readFileSync(dest,'utf8'))
  else writeFileSync(dest,content,{flag:'wx'})
}
