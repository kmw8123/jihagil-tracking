import {WalkingSync} from './walking.mjs'

// The previous clock counted stationary ticks against the limited approach.
// A stop may clear a hypothesis, but cannot move the cursor or set the floor.
export class RestartSync extends WalkingSync{
  step(input){
    const stopped=!!input.delta&&Math.hypot(...input.delta)<.04
    const result=super.step(input)
    if(stopped)this.pending=null
    return result
  }
}
