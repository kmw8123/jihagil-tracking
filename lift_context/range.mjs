import {gap,levelCode} from '../station_system/tracking.mjs'
// One nanometre compensates accumulated floating-point addition in local metres.
// This tolerance does not relax line of travel, fare, height or any wall check.
export const inRange=distance=>Number.isFinite(distance)&&distance>=0&&distance<=1.2+1e-9
export function compatible(u,c){
 return !!u&&Array.isArray(u.point)&&u.point.length===3&&u.point.every(Number.isFinite)&&
  c.id===u.id&&c.from.floor===u.floor&&c.paid===u.paid&&inRange(gap(c.from.point,u.point))&&
  c.approachable(u)&&(c.to.point[1]-c.from.point[1])*(levelCode(c.to.floor)-levelCode(c.from.floor))>0
}
