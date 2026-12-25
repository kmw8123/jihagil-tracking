// A connector is known geography, never a selected destination. The motion
// classifier and floor estimator must independently agree on a unique exit.
import {levelCode,gap} from '../station_system/tracking.mjs';
import {LiftDetector} from './detector.mjs';
export class LiftSession {
  constructor(links,detector){
    this.links=links;
    this.detector=detector;
    this.lastArrival=-Infinity;
    this.clear();
  }
  static fromModel(links,model){return new LiftSession(links,new LiftDetector(model));}
  clear(){
    this.armed=null;this.confirmed=null;this.prior=null;
  }
  advance(surface,ms,sensorMs,position,batch){
    const event=this.detector.update(ms,batch);
    if(event.ms!==ms)throw new RangeError('Mismatched observation time');
    if(!position||position.length!==3||!position.every(Number.isFinite)||
        !Number.isSafeInteger(sensorMs)||sensorMs<0||ms-sensorMs>501||sensorMs>ms){
      this.clear();return null;
    }
    const [x,z,newLevel]=position,local=[x,0,z],here=levelCode(surface.floor);
    const nearby=link=>surface.id===link.id&&surface.floor===link.from.floor&&
      surface.paid===link.paid&&gap(surface.point,link.from.point)<=1.2;
    const strong=(event.direction===1||event.direction===-1)&&
      Number.isFinite(event.deltaHeight)&&event.deltaHeight*event.direction>=1.5;
    if(this.armed&&(ms-this.armed.ms>4000||!this.armed.choices.some(nearby))){
      this.armed=null;this.confirmed=null;
    }
    if(this.prior&&ms-this.prior.ms>4000)this.prior=null;
    if(this.armed&&event.direction&&event.direction!==this.armed.direction){
      this.clear();return null;
    }
    // A ride can last longer than the release grace. Only fresh, continuing
    // motion can keep the original candidates alive. Never add new doors.
    if(this.armed&&strong&&sensorMs>this.armed.sensorMs){
      this.armed.ms=ms;this.armed.sensorMs=sensorMs;
    }
    if(!this.armed&&this.prior&&sensorMs>this.prior.sensorMs&&ms-this.lastArrival>=3000&&strong){
      const choices=this.prior.links.filter(link=>nearby(link)&&
        event.direction*(link.to.point[1]-link.from.point[1])>0&&
        event.direction*(levelCode(link.to.floor)-here)>0&&link.approachable(surface));
      if(choices.length){
        this.armed={ms,sensorMs,direction:event.direction,choices};
        this.prior=null;
      }
    }
    if(!this.armed&&!event.direction&&ms-this.lastArrival>=3000){
      if(here!==newLevel||gap(local,surface.point)>2){this.prior=null;return null;}
      const links=this.links.filter(link=>nearby(link)&&link.approachable(surface));
      this.prior=links.length?{ms,sensorMs,links}:null;
    }
    const match=this.armed?.choices.filter(link=>nearby(link)&&levelCode(link.to.floor)===newLevel&&
        gap(local,link.to.point)<=2&&link.approachable(surface))??[];
    if(match.length!==1){this.confirmed=null;return null;}
    const link=match[0],prev=this.confirmed;
    if(prev&&prev.link===link&&ms-prev.ms===500&&sensorMs>prev.sensorMs){
      const result=link.arrival(surface);
      this.clear();
      if(!result||result.id!==surface.id||result.floor!==link.to.floor||
          result.paid!==surface.paid||gap(result.point,link.to.point)>.25)return null;
      this.lastArrival=ms;
      return result;
    }
    this.confirmed={link,ms,sensorMs};
    return null;
  }
}
