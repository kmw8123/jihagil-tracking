import {ObservedSurface} from './step.mjs'

// Keep the same connected trajectory, but only reveal an extra reading when
// the estimated floor and the walkable surface agree right now.
export class ConfirmedCrossing extends ObservedSurface{
  step(input){
    const v=super.step(input)
    if(v.source!=='approaching')return v
    const {station,ms,sensorMs,fieldVerified,approach}=v
    return {station,ms,sensorMs,fieldVerified,approach,status:'level_pending'}
  }
}
