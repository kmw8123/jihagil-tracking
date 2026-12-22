"""Matched success changes for the same surveyed points, preserving whole routes."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from .model import candidates,NAMES,shown
from .steady import assets
from .validate import HERE,load,cache,mode,path,grade,source,success,verify,YEARS,VAL
from paired.score import tables


def pair(a,b):
    return dict(both=int((a&b).sum()),gained=int((~a&b).sum()),lost=int((a&~b).sum()),
                neither=int((~a&~b).sum()))


def one(job):
    data = load(cache(*job))
    a = mode(load(path(job)),'combined')
    b = mode(load(cache(*job,kind='modes')),'combined')
    index,_ = assets(job[0])
    fix = NAMES.index('local')
    raw = data['combined_z']
    if np.array_equal(a['prior'],b['prior'],equal_nan=True):
        z = raw
    else:
        z,_ = candidates(b,data['combined_pts'],data['combined_prob'],index)
    tracks = dict(prior=a['prior'],normal=shown(a,raw[:,fix]),denied=shown(b,z[:,fix]),
                  greedy=data['combined_greedy'],blend=data['combined_blend'])
    return grade(job,a,tracks)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:groups[(r[0],r[1])].append(r[2])
    stats = {k:np.vstack([r[2][k] for r in rows]) for k in rows[0][2]}
    valid = {k:success(x) for k,x in stats.items()}
    result = dict(records=len(rows),route_groups=len(groups),
                  paired={k:pair(valid[k],valid['normal']) for k in ('prior','greedy','blend')},
                  remove_gps=pair(valid['normal'],valid['denied']),
                  normal=tables(stats['normal']),denied=tables(stats['denied']))
    delta = []
    for records in groups.values():
        v = {k:success(np.vstack([r[k] for r in records])).mean() for k in ('normal','greedy')}
        delta.append(v['normal']-v['greedy'])
    result.update(better_routes=int((np.array(delta)>0.).sum()),worse_routes=int((np.array(delta)<0.).sum()),
                  tied_routes=int((np.array(delta)==0.).sum()))
    return result


if __name__=='__main__':
    jobs = [(yr,'validation',i) for yr in YEARS for i in range(VAL[yr])]
    with ProcessPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(one,jobs))
    report = {name:summarize([r for r in records if r[0]==name or name=='all']) for name in ('all',*YEARS)}
    for k in ('normal','denied'):
        prev = json.loads((HERE/f'steady_{k}_combined.json').read_text())['scores']
        for yr,res in report.items():
            for field,v in res[k].items():assert prev[yr]['all']['control'][field]==v
    print(report['all'],flush=True)
    verify(HERE/'paired.json',report)
