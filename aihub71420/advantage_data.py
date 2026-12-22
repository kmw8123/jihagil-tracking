"""Training-only OOF signals and a causal proxy for the existing display.

The actual passage_match controller cache is development-only. Do not learn from it.
Keep a strict route-exclusion arm and an explicit session-exclusion arm for
familiar corridors. The two arms are paired views, not independent walks.
"""
from collections import defaultdict,Counter
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from corridor_bank.train import destination,load,motion_file,inertial,apply_guard,load_config
from corridor_bank.controller import steer,smooth
from causal_audit.isolated import isolated
from signal_match.score import undirected,seq
from .timing import measurements,ROOT,station_models,hashfile
from .station_transfer import YEARS
from .transfer_data import gather,split_indices,atlas_for

OUT=ROOT/'advantage'


def sessions(markers):
    counts=defaultdict(int)
    starts={}
    fold=[]
    for y in markers:
        key=undirected(seq(y))
        # No measurement of this walk can enter its reference map.
        fold.append((starts.setdefault(key,len(starts))+counts[key])%4)
        counts[key]+=1
    fold=np.array(fold)
    for i in range(4):
        yield i,np.flatnonzero(fold!=i),np.flatnonzero(fold==i)


def proxy(yr,i,fold):
    h=load(destination(yr,i))
    if h['s']!=fold:
        raise ValueError('Held route mismatch')
    d=load(motion_file(yr,i))
    v=apply_guard(inertial((yr,'train',i),d),d['v'],*load_config())
    data=dict(d,v=v)
    goal=isolated(data,h['pts'],h['p'].astype(float))
    scr=smooth(data,steer(data,goal,'adaptive'))
    return dict(t=d['t'],prior=d['prior'][:,0]+1j*d['prior'][:,1],level=d['prior'][:,2],
                active=v,take=np.zeros(len(v),bool),goal=goal,screen=scr)


def train_file(year,i):
    if year not in YEARS or i<0:
        raise ValueError('Training only')
    return OUT/f'train-{year}-{i}.npz'


def make(year,models):
    rows,marks=gather(year)
    by_walk={}
    n=Counter()
    for kind,split in [('route',split_indices),('session',sessions)]:
        seen=set()
        for fold,ref,query in split(marks):
            if np.intersect1d(ref,query).size or len(ref)+len(query)!=len(rows):
                raise ValueError('Invalid radio split')
            keys,atlas,_=atlas_for(rows,ref)
            for k in query:
                i=int(k)
                if i in seen:
                    raise ValueError('Repeated walk')
                seen.add(i)
                if kind=='route':
                    by_walk[i]=proxy(year,i,fold)
                rec=by_walk[i]
                a,c=measurements(rows[i][0],rec['t'],models,keys,atlas)
                rec[kind]=a
                n[kind]+=c
        if len(seen)!=len(rows):
            raise ValueError('Incomplete split')
    digests={}
    for i,rec in by_walk.items():
        path=train_file(year,i)
        np.savez(path,**rec)
        digests[path.name]=hashfile(path)
        n.update(walks=1,ticks=len(rec['t']))
    return n,digests


def main():
    OUT.mkdir(exist_ok=True)
    models,hashes=station_models()
    cfg={'models':hashes,'counts':{},'walks':{},'source':hashfile(Path(__file__))}
    for year in YEARS:
        counts,digests=make(year,models)
        print(year,dict(counts),flush=True)
        cfg['counts'][year]=counts
        cfg['walks'].update(digests)
    if len(cfg['walks'])!=311 or hashfile(Path(__file__))!=cfg['source']:
        raise ValueError('Training changed')
    (ROOT/'advantage-data.json').write_text(json.dumps(cfg,indent=2),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
