// Destination-free bridge for a single foreground native subscription.
import {DeviceWalk} from '../phone_motion/live.mjs'
const ns=x=>Number.isSafeInteger(x)&&x>=0
function check(x){if(!x)throw RangeError('Unexpected motion packet')}

export class Bridge{
  #token; #station; #factory; #device=null; #sealed=-1; #closed=false; #baro=false
  #decorate
  constructor({token,station,create,decorate}){
    check(Number.isSafeInteger(token)&&token>0&&typeof station==='string'&&station.length&&
      typeof create==='function')
    this.#token=token
    this.#station=station
    this.#factory=create
    this.#decorate=decorate
  }
  get running(){return !!this.#device}
  get closed(){return this.#closed}
  get late(){return this.#device?.phone.counts.late??0}
  end(){
    if(this.#closed)return
    this.#closed=true
    this.#device?.walk.close?.()
    this.#device?.close()
    this.#decorate=null
    this.#device=null
    this.#factory=null
  }
  accept(packet){
    if(this.#closed||packet?.token!==this.#token)return []
    try{
      const {kind}=packet
      if(kind==='stop'||kind==='unavailable'){this.end();return []}
      if(kind==='start'){
        check(!this.running&&typeof packet.baro==='boolean')
        this.#baro=packet.baro
        const session=this.#factory()
        this.#device=new DeviceWalk({station:this.#station,session,delayNs:10e6})
        if(this.#decorate)this.#device.walk=this.#decorate(this.#device.walk,session)
        return []
      }
      const {untilNs,rows}=packet
      check(kind==='batch'&&this.running&&ns(untilNs)&&untilNs>this.#sealed&&
          Array.isArray(rows)&&rows.length<=2048)
      const out=[]
      let clock=this.#sealed
      for(const row of rows){
        check(Array.isArray(row)&&row.length===4)
        const [t_ns,recv_ns,channel,values]=row
        check(ns(t_ns)&&ns(recv_ns)&&recv_ns>=clock&&recv_ns>this.#sealed&&recv_ns<=untilNs&&
              t_ns<=recv_ns&&(channel!=='baro'||this.#baro))
        clock=recv_ns
        out.push(...this.#device.push({station:this.#station,channel,values,t_ns,recv_ns}))
      }
      out.push(...this.#device.flush(untilNs))
      this.#sealed=untilNs
      return out
    }catch(e){
      this.end()
      throw e
    }
  }
}

// This comparator never enters the estimator. Exclude remote origin translations,
// future fixes, stale fixes and unsupported output. Compare in station metres.
export class Comparator{
  #token; #project; #last=null
  constructor(token,project){this.#token=token;this.#project=project}
  observe({token,motionNs,receivedNs,fix}){
    if(token!==this.#token||!ns(motionNs)||!ns(receivedNs)||motionNs>receivedNs||
       receivedNs-motionNs>1e9||!fix||!Number.isFinite(fix.latitude)||!Number.isFinite(fix.longitude)||
       !Number.isFinite(fix.accuracy)||fix.accuracy<=0||fix.accuracy>35||
       this.#last&&(motionNs<=this.#last.motionNs||receivedNs<this.#last.receivedNs))return false
    let q
    try{q=this.#project(fix.latitude,fix.longitude)}catch{return false}
    if(!q||!Number.isFinite(q.x)||!Number.isFinite(q.z))return false
    this.#last={motionNs,receivedNs,x:q.x,z:q.z}
    return true
  }
  difference(row,translated=false){
    const last=this.#last
    if(translated||!last||row.status!=='mapped'||!row.point||!row.point.every(Number.isFinite)||
       !ns(row.receivedNs)||!ns(row.ms*1e6)||row.receivedNs<last.receivedNs||
       row.ms*1e6<last.motionNs||row.ms*1e6-last.motionNs>1e9)return null
    return Math.hypot(row.point[0]-last.x,row.point[2]-last.z)
  }
}

// The application supplies a new independent surface; never share the avatar's
// mutable mover, gate state, route, target, camera heading or subsequent pose.
export function planarUnit(station,initial,level,local){
  let point=initial.slice()
  check(point.length===3&&point.every(Number.isFinite)&&Number.isInteger(level.code))
  return {id:station,floor:level.name,accepts:code=>code===level.code,
    get paid(){return local.paid()},get point(){return point},
    move(dx,dz){
      const length=Math.hypot(dx,dz)
      if(!Number.isFinite(length)||length>1.50001)throw RangeError('Unsafe map step')
      if(length<=1e-8)return false
      const n=Math.ceil(length/.15)
      let changed=false
      for(let i=0;i<n;i++){
        const next=local.walk(point.slice(),[point[0]+dx/n,point[1],point[2]+dz/n],level.name)
        if(!next)break
        check(next.length===3&&next.every(Number.isFinite))
        const advance=Math.hypot(next[0]-point[0],next[2]-point[2])
        check(advance<=.15001)
        point=next.slice()
        if(advance>.0001)changed=true
      }
      return changed
    }}
}
