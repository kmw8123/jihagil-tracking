// Trusted PC checkout only. Resolve registered bank membership, not individual trips.
import {registerHooks} from 'node:module';
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {resolve,sep} from 'node:path';
if(readFileSync(0,'utf8')!=='bank-membership-v1')throw Error('Expected local pipe');
const root=pathToFileURL(resolve('.')+sep);
const src=new URL('src/',root).href;
const hooks=registerHooks({resolve(path,ctx,next){
  const local=ctx.parentURL?.startsWith(src)&&path.startsWith('.')&&!/\.\w+$/.test(path);
  return next(local?path+'.ts':path,ctx);
}});
const {stationFareCuts}=await import(src+'domain/stationFareZones.ts');
const {parseIsometricCatalog}=await import(src+'domain/isometricCatalog.ts');
hooks.deregister();
const {gatePassages}=parseIsometricCatalog(JSON.parse(readFileSync(new URL('public/models/gangnam-isometric-catalog.json',root))));
const seen=new Set();
const rows=stationFareCuts.flatMap(c=>c.banks.map(b=>b.centers.map((center,i)=>{
  const gate=gatePassages.find(g=>g.id==='gate-'+b.id+'-lane-'+i);
  const lateral=c.axis==='x'?2:0;
  if(!gate||seen.has(gate.id)||gate.floor!==c.floor||gate.a[lateral]!==center||gate.b[lateral]!==center)
    throw Error('Ambiguous gate membership');
  seen.add(gate.id);
  return [gate.floor,gate.a,gate.b,gate.width];
})));
if(seen.size!==gatePassages.length||seen.size!==36||rows.length!==11)throw Error('Unexpected bank layout');
process.stdout.write(JSON.stringify(rows));
