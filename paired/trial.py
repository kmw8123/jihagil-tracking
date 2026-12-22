from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
from tracking.source import dump
from .cache import slots,record,load_geo,HERE
from .score import collect,groups
from .bridge import locate
from .landings import connections

SETTINGS={'near':dict(limit=13.),'wide':dict(limit=38.),'recover':dict(limit=38.,reset=.6),
          'heading':dict(limit=38.,reset=.6,conf=1.2)}
def single(job):
    year=job[0]
    x=record(job)
    r,o,d,start,a,b=x
    g=load_geo(year)
    raw=connections(year)
    variants={'base':b}
    use={}
    for name,kw in SETTINGS.items():
        variants[name],use[name]=locate(d,g,raw,start[3],**kw)
    return list(groups(job,x,variants)),use

def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        out=[]
        for i,row in enumerate(pool.map(single,slots('validation'))):
            out.append(row)
            if i%8==0:print(i+1,flush=True)
    result=collect(r for r,u in out)
    for k,d in result.items():
        print(k,[(n,d[n]['pass5']) for n in ('all','2019','2020','2022','2025','change','stable')])
    assert result['base']==json.loads((HERE/'validation_baseline.json').read_text())
    selected=max(result,key=lambda k:(result[k]['all']['pass5'],result[k]['all']['pass3']))
    dump(HERE/'validation_xy.json',dict(selected=selected,settings=SETTINGS,results=result,
           transfers={k:sum(u[k] for r,u in out) for k in SETTINGS}))
if __name__=='__main__':main()
