import {alignmentKey} from './frame.mjs';
import {exercise} from './exercise.mjs';
import {source} from './source.mjs';
import {primary,extended} from './inventory.mjs';
const app=await source(process.argv[2]);
try{
  for(const station of app.locations){
    const world=station.key.startsWith('l1-')?await extended(app,station):primary(app,station);
    world.row.registration=alignmentKey(app,station,world.row.digest);
    world.row.replay=await exercise(app,station,world);
    console.log(JSON.stringify(world.row));
  }
}finally{await app.close()}
