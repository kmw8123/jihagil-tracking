// Causal sensor packets use seconds from the same monotonic clock as the
// receiver. Only complete observations received by now may be consumed.
import {features} from '../carry_pressure/portable.mjs';

function check(ok){ if(!ok)throw new RangeError('Invalid sensor sample or clock'); }
export class LiftDetector {
  constructor(model){
    this.model=model;
    this.acc=[];this.gyro=[];this.pressure=[];
    this.time=null; this.previous=0;
  }
  update(ms,{acc=[],gyro=[],pressure=[]}={}){
    check(Number.isSafeInteger(ms)&&ms>=0&&(this.time===null||ms===this.time+500));
    const now=ms/1000;
    const batch=[[this.acc,acc,4],[this.gyro,gyro,4],[this.pressure,pressure,2]];
    for(const [,rows,n] of batch){
      let last=-Infinity;
      for(const row of rows){
        check(row.length===n&&row.every(Number.isFinite)&&row[0]>=0&&
          (this.time===null||row[0]>this.time/1000)&&row[0]>=last&&row[0]<=now);
        last=row[0];
      }
    }
    for(const [dst,rows] of batch){
      for(const row of rows)dst.push([...row]);
      const first=dst.findIndex(x=>x[0]>now-12);
      if(first!==0)dst.splice(0,first<0?dst.length:first);
    }
    this.time=ms;
    const x=features(this.acc,this.gyro,this.pressure),pred=this.model.predict(x);
    const fresh=a=>a.length>0&&now-a.at(-1)[0]<=1;
    const direction=pred.label==='ElevatorUp'?1:pred.label==='ElevatorDown'?-1:0;
    const candidate=direction&&fresh(this.acc)&&fresh(this.pressure)&&
      x[24]===1&&x[25]*direction>=1.5&&x[35]*direction>=.7?direction:0;
    const accepted=candidate&&candidate===this.previous;
    this.previous=candidate;
    return {ms,label:pred.label,deltaHeight:x[25],direction:accepted?direction:0};
  }
}
