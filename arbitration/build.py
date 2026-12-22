"""Generate predictions before reading any non-initial reference labels. All arrays are local."""
from concurrent.futures import ProcessPoolExecutor
import sys, json
from pathlib import Path
import numpy as np
from tracking.motion import encode
from tracking.source import ROOT,LOCAL
from recovery.refresh import refreshed
from recovery.beam import state
from recovery.selector import penalties
from .features import describe

def geometry(year):
    folder=LOCAL/year
    g=dict(np.load(folder/'map.npz'))
    if year=='2020':
        h=np.load(folder/'elev.npz')['heights']
        g['heights']=h
        for k in ('xyz','landmarks'):
            g[k][:,2]=np.interp(g[k][:,2]/g['height'],g['levels'],h)
    return g

def predict(raw,o,start,g):
    weights=dict(np.load(ROOT/'models/ipin2025/speed.npz'))
    choices,_=refreshed(raw,o,start,g,weights)
    classifier=json.loads((ROOT/'floors/linear_2022.json').read_text())
    from recovery.refresh import deduplicate
    raw={**raw,"GNSS":deduplicate(raw["GNSS"],o["t"],start[0])}
    s=state(raw,start,o,g,weights,classifier)
    pf=choices['pf'];beam=choices['registration']
    features=describe(pf,beam,g,s,o)
    return dict(x=features,pf=pf,beam=beam,hybrid=choices['hybrid'],t=o['t'],valid=o['valid'])

def one(pair):
    year,path=pair
    folder=LOCAL/year
    dest=folder/'candidate_cache_v1'/path.name
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():return
    source=dict(np.load(path))
    y=source.pop('POSI')
    o=dict(np.load(folder/'features'/path.name))
    g=geometry(year)
    data=predict(source,o,y[0].copy(),g)
    # Store the separate target only for supervised fit or validation.
    temp=dest.with_suffix('.part')
    with temp.open('wb') as f:np.savez_compressed(f,**data,y=y,origin=g['origin'])
    temp.replace(dest)

def main():
    work=[]
    for part in ('validation','train'):
        groups=[[(year,n) for n in sorted((LOCAL/year/part).glob('*.npz'))] for year in ['2020','2022','2025']]
        while any(groups):
            for seq in groups:
                if seq:work.append(seq.pop(0))
    if len(work)!=278:raise ValueError(f'Expected 278 unique source recordings, got {len(work)}')
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,_ in enumerate(pool.map(one,work)):
            if i%20==0:print(i+1,len(work),flush=True)
if __name__=='__main__':main()
