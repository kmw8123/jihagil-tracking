"""Predefined sensor-only candidates. Separate sensor-fusion validation and blind scoring."""
from .source import TARGET,SITE,YEAR,dump,sha,ROOT
from .evaluate import validation,run,scoring,metrics
from concurrent.futures import ProcessPoolExecutor
import json,sys,numpy as np

def options():
    return {'initial':dict(sigma=6.0),
            'corners':dict(sigma=3.,enhanced=True,attitude=True,fallback=YEAR),
            'broad':dict(sigma=5.,enhanced=True,attitude=True,fallback=YEAR)}

def one(i):
    name,raw,y,obs=next(validation({i}))
    result=run([(name,raw,y,obs)],options())
    dump(SITE/'validate'/f'{i}.json',result)
    print(name,{k:v['joint'] for k,v in result['summary'].items()},flush=True)
    return name

def main():
    ids=range(24 if YEAR=='2022' else 2)
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(one,ids))
    sessions={}
    for i in ids:
        sessions.update(json.loads((SITE/'validate'/f'{i}.json').read_text())['sessions'])
    ok={k:sum(v['metrics'][k]['joint'] for v in sessions.values()) for k in next(iter(sessions.values()))['metrics']}
    total=sum(v['metrics']['start']['references'] for v in sessions.values())
    selected=max(options(),key=lambda k:ok[k])
    dump(TARGET/'validation.json',dict(candidates=options(),sessions=sessions,correct=ok,total=total,selected=selected))
    print(YEAR,ok,total,selected)

if __name__=="__main__":main()
