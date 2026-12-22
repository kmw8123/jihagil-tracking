"""Validation development only. A year never switches to a different setting after scoring."""
import json,sys
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tracking.source import LOCAL,ROOT,dump
from tracking.evaluate import evaluate,metrics
from .radio import anchors,correct
from .track import channels,load_geo,locate

HERE=Path(__file__).resolve().parent
YEARS=('2019','2020','2022','2025')
SETTINGS=dict(inertial=(.4,False),vector=(.4,True),weak=(.08,True))
def one(job):
    year,name=job
    folder=LOCAL/year
    def read(k):
        with np.load(folder/k/(name+'.npz')) as f:return dict(f)
    r=read("validation"); y=r.pop("POSI")
    o=read("features"); a=read('ahrs')['a']
    g=load_geo(year)
    data=channels(r,o,y[0],g,a)
    out={}
    for k,config in SETTINGS.items():
        p=locate(data,g,*config)
        if k=='vector' and year!='2019':
            radio=anchors(year,name,g,o['t'])
            options=correct(data,p,radio,np.isfinite(o['p'][0]))
            for m,v in options.items():out[m]=evaluate(o['t'],v,y,g['origin'])
        out[k]=evaluate(o['t'],p,y,g['origin'])
    return year,out

def main(years):
    batches=[]
    for year in years:
        assert year in YEARS
        items=json.loads((ROOT/'models'/('ipin'+year)/'splits.json').read_text())['splits']['validation']
        batches.extend([(year,r['id']) for r in items])
    results={y:defaultdict(list) for y in years}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for y,res in pool.map(one,batches):
            for k,v in res.items():results[y][k].append(v)
    total=defaultdict(list)
    stats={}
    for y,group in results.items():
        stats[y]={}
        for k,series in group.items():
            total[k]+=series
            stats[y][k]=metrics(np.vstack(series))
    stats['all']={k:metrics(np.vstack(series)) for k,series in total.items()}
    for name,d in stats.items():print(name,{k:v['joint'] for k,v in d.items()},d['inertial']['references'])
    optional={}
    for k,series in total.items():
        if k not in SETTINGS:
            optional[k]=stats['all'].pop(k)
        else:
            optional[k]=metrics(np.vstack(sum([results[y][k] for y in years if y!='2019'],[]))) if len(years)>1 else None
    chosen=max(stats['all'],key=lambda k:(stats['all'][k]['joint'],stats['all'][k]['joint_3m_pct']))
    if tuple(years)==YEARS:
        dump(HERE/'development.json',dict(records=len(batches),selected=chosen,results=stats,radio_subset=optional))

if __name__=='__main__':main(sys.argv[1:] or YEARS)
