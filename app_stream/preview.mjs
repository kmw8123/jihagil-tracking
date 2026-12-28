// Imported only in the local experimental web build.
import {comparison} from './session.mjs'
import {TimeModel} from '../temporal_live/live.mjs'
import {decode} from '../stride_bridge/live.mjs'
import {paceBytes,timeSpec,inertialBytes,pressureBytes,locomotion} from 'virtual:jihagil-weights'
import {loadVertical} from '../vertical_feed/live.mjs'
import {geoToStation} from 'virtual:jihagil-geo'

const bytes=k=>Uint8Array.from(atob(k),c=>c.charCodeAt(0))
// A bad private model must never disable the primary GPS subscription.
const vertical=await loadVertical(bytes(inertialBytes),bytes(pressureBytes)).catch(()=>null)
let decoded
function model(){
  if(!decoded)decoded={weights:new TimeModel(timeSpec),pace:decode(bytes(paceBytes)),vertical,locomotion}
  return decoded
}

function view(){
  const panel=document.createElement('div')
  panel.dataset.motionLab='1'
  panel.style.cssText='position:fixed;z-index:5000;top:148px;left:12px;max-width:calc(100vw - 24px);font:600 13px system-ui;color:#10223f;background:white;padding:8px;border:1px solid #abc;border-radius:12px;box-shadow:0 2px 8px #182a4417;'
  const button=document.createElement('button')
  button.style.cssText='padding:8px;color:#1558b9;background:white;border:0;font:inherit'
  button.textContent='센서 비교 시험'
  panel.append(button)
  const status=document.createElement('span')
  const dialog=document.createElement('dialog')
  dialog.style.cssText='width:min(90vw,360px);padding:22px;color:#14243b;background:white;border:none;border-radius:18px;font:16px/1.6 system-ui'
  const form=document.createElement('form')
  form.method='dialog'
  const label=document.createElement('label')
  label.textContent='선택한 출발점에 서 있는 경우에만 시험하세요. 역 지도에서 확인한 첫 진행 방향을 입력하세요. 지도 좌표 +X가 0°, +Z가 90°입니다. 방향을 모르면 취소하세요.'
  const field=document.createElement('input')
  field.type='number';field.required=true;field.min='0';field.max='359.999';field.step='any'
  field.autocomplete='off';field.placeholder='출발 방향 (0~359°)'
  field.style.cssText='display:block;font:inherit;margin:16px 0;width:100%;padding:8px'
  label.append(field)
  const cancel=document.createElement('button'),accept=document.createElement('button')
  cancel.type='button';cancel.textContent='취소';accept.textContent='방향 확인'
  for(const b of [cancel,accept])b.style.cssText='min-height:44px;margin-right:8px;padding:8px 14px;border:0;border-radius:9px;font:inherit;color:#1558b9;background:#eef5ff'
  cancel.onclick=()=>dialog.close()
  form.append(label,cancel,accept)
  dialog.append(form)
  return {
    offer(start,close){
      document.body.append(panel,dialog)
      button.onclick=()=>dialog.showModal()
      form.onsubmit=e=>{
        e.preventDefault()
        if(!field.checkValidity())return
        const degrees=field.valueAsNumber
        dialog.close()
        button.textContent='시험 종료'
        button.onclick=close
        status.textContent='센서 연결 중'
        panel.prepend(status)
        start(degrees)
      }
    },
    show({level,ms,separation,status:state,reason}){
      const why={unknown:'출발층 재설정 필요',unsupported:'시설 정보 부족',intermediate:'중간 정차 확인 중'}
      const text=level??why[reason]??(state==='missing'?'신호 대기':state==='blocked'?'이동 차단':state==='level_pending'?'층 이동 확인 중':'위치 미확정')
      status.textContent='센서 '+text+' · '+(ms/1000).toFixed(1)+'초'+
         (separation===null?'':' · GPS 차이 '+separation.toFixed(1)+'m')
    },
    close(){dialog.close();panel.remove();dialog.remove()}
  }
}
export function attach(token,config){
  if(!window.StationMotion||!config||!vertical)return
  return comparison(token,config,model,geoToStation,view())
}
