"""Pack causal 2 Hz samples, reference locations remain separate for fit/scoring."""
import numpy as np
import json,sys
from concurrent.futures import ProcessPoolExecutor
from .ingest import CACHE
from tracking.motion import encode
from tracking.attitude import propagate

def transform(data):
    y=data['labels']
    empty=dict(t=np.array([]),turn=np.array([]),valid=np.array([],bool),X=np.empty((0,88)),y=y)
    if min(len(data['ACCE']),len(data['GYRO']))<2:return empty
    # Duration and missing intervals come from phone channels, never from the last label.
    end=max(data['ACCE'][-1,0],data['GYRO'][-1,0])
    if end<.5 or end>7200:return empty
    raw=dict(ACCE=data['ACCE'],GYRO=data['GYRO'],GNSS=np.empty((0,4)),PRES=np.empty((0,2)))
    o=encode(raw,0.)
    o.pop('p')
    o['turn']=propagate(raw,0.,o['t'])
    o['X']=o['X'].astype(np.float32)
    return dict(**o,y=y)

def process(path):
    dest=CACHE/'features'/path.parent.name/path.name
    if dest.exists():return 0
    with np.load(path) as f:d=transform(dict(f))
    temp=dest.with_suffix('.partial')
    with temp.open('wb') as f:np.savez(f,**d)
    temp.replace(dest)
    return int(d['valid'].sum())

def main():
    parts=sys.argv[1:] or ['train','validation']
    paths=[]
    for part in parts:
        if part not in ('train','validation','test'):raise ValueError(part)
        (CACHE/'features'/part).mkdir(exist_ok=True,parents=True)
        paths.extend(sorted((CACHE/'records'/part).glob('*.npz')))
    total=0
    with ProcessPoolExecutor(max_workers=3) as p:
        for i,n in enumerate(p.map(process,paths,chunksize=25)):
            total+=n
            if i%1000==0:print(i,len(paths),total,flush=True)
    print('New valid ticks',total)

if __name__=='__main__':main()
