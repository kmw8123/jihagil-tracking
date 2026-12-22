"""Comparative replay on the already-scored IPIN test recordings. No retuning."""
from pathlib import Path
import json, re, importlib
import numpy as np
from tracking.source import ROOT, LOCAL, YEAR, parse, dump
from tracking.motion import encode, predict
from tracking.train import xy
from tracking.evaluate import evaluate,metrics
from tracking.score import checksum
from signalstudy.run import cached,Inputs,Fingerprint
from .extract import parse as orientation, HEADER
from .track import load_geo,channels,locate
from .posterior import decode
from .run import SETTINGS,HERE

def rf_predict(blob,r,o,d,g,bundle):
    src,model=bundle
    fixed=encode(r,0.)
    v=predict(fixed,src.model)
    radio=b"\n".join(re.findall(rb"(?m)^(?:WIFI|BLE4);[^\r\n]+",blob))
    kernel,proto,q=model.likelihood(radio,fixed['t'],v)
    ix=np.searchsorted(fixed['t'],o['t'],side='right')-1
    ok=(ix>=0)&(o['t']-fixed['t'][ix]<=.501)&d['valid']
    ix=np.maximum(0,ix)
    ok&=q[ix]>1e-6
    logits=(8*kernel[ix]+10*proto[ix]).astype(float)
    logits[~ok]=0.
    xyz=model.sites.copy()
    xyz[:,0]*=np.cos(np.deg2rad(g['origin'][0]))/np.cos(np.deg2rad(src.origin[0]))
    xyz[:,:2]+=xy(np.r_[0.,src.origin,0.][None],g['origin'])[0]
    path=np.cumsum(.5*d['old']*d['gyro'])
    return decode(logits,xyz,ok,np.isfinite(o['p'][0]),d['floor'],path,d['az'],q[ix])['floor']

def main():
    if not (ROOT/'models'/('ipin'+YEAR)/'test.json').exists():raise ValueError("Use already-scored partitions only")
    reader=importlib.import_module('discovery.ipin'+YEAR if YEAR in ('2019','2020') else 'tracking.source')
    assert json.loads((HERE/'development.json').read_text())['selected']=='inertial'
    assert json.loads((HERE/'radio_development.json').read_text())['selected']=='floor'
    g=load_geo(YEAR)
    if YEAR!='2019':
        src=Inputs(LOCAL,YEAR)
        bundle=src,Fingerprint(cached(src,'train'))
    errs=[];sessions=[]
    with reader.archive() as z:
        for name in reader.split_members(z.namelist())['test']:
            blob=z.read(name)
            r=parse(blob);r.pop("POSI")
            a=orientation(blob,headerless=HEADER not in blob[:8192])
            y=reader.scoring_refs(z,name)
            if np.max(abs(y[:,1:3]-g['origin']))>.25:raise ValueError('Georeference')
            o=encode(r,y[0,0])
            d=channels(r,o,y[0].copy(),g,a)
            pred={'inertial':locate(d,g,*SETTINGS['inertial'])}
            if YEAR!='2019':pred['radio']=rf_predict(blob,r,o,d,g,bundle)
            e={k:evaluate(o['t'],p,y,g['origin']) for k,p in pred.items()}
            sessions.append({k:metrics(v) for k,v in e.items()})
            errs.append(e)
    summary={k:metrics(np.vstack([e[k] for e in errs])) for k in errs[0]}
    hashes={p.name:checksum(p) for p in sorted(HERE.glob('*.py'))}
    report=dict(year=YEAR,exposure="previously scored comparative replay",metrics=summary,
                sessions=sessions,hashes=hashes)
    file=HERE/(YEAR+'_regression.json')
    if file.exists():
        if json.loads(file.read_text())!=report:raise ValueError("Results changed")
    else:dump(file,report)
    print(YEAR,{k:(v['joint'],v['references'],v['joint_3m_pct'],v['floor_pct']) for k,v in summary.items()},flush=True)
if __name__=='__main__':main()
