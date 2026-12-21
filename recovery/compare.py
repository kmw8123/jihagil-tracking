"""Development replay only on previously scored records."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import json,sys
from tracking.source import ROOT,TARGET,SITE,YEAR,dump,archive,split_members
from tracking.evaluate import validation,scoring,evaluate,metrics
from tracking.signals import localize,train
from .beam import locate,state

def paths(name,raw,y,obs,rf):
    geo=dict(np.load(SITE/'map.npz'))
    model=dict(np.load(TARGET/'speed.npz'))
    weights=json.loads((ROOT/'floors'/f"linear_{YEAR}.json").read_text())
    s=state(raw,y[0],obs,geo,model,weights)
    return {key:evaluate(obs['t'],locate(s,geo,radio),y,geo['origin']) for key,radio in [('sensors',None),('wireless',rf)]}

def validate(i):
    name,r,y,o=next(validation({i}))
    return paths(name,r,y,o,np.load(SITE/'rf'/(name+'.npz'))['pred'])

def replay():
    if not (TARGET/'test.json').exists():raise ValueError("Replay requires an already completed test")
    with archive() as z:
        trained=train(z,dict(np.load(SITE/'map.npz')))
        for i,(name,r,y,o) in enumerate(scoring()):
            b=z.read(split_members(z.namelist())['test'][i])
            yield paths(name,r,y,o,localize(b,o['t'],trained))

def main():
    part=sys.argv[1]
    if part=='validation':
        with ProcessPoolExecutor(max_workers=3) as p:
            res=list(p.map(validate,range(24 if YEAR=='2022' else 2)))
    elif part=='replay':res=list(replay())
    else:raise ValueError(part)
    totals={k:metrics(np.vstack([s[k] for s in res])) for k in res[0]}
    dump(ROOT/'recovery'/f'{YEAR}_{part}.json',dict(summary=totals,split=part,records=[{k:metrics(x) for k,x in r.items()} for r in res]))
    print(YEAR,part,{k:(v['joint_pct'],v['median_m']) for k,v in totals.items()})

if __name__=='__main__':main()
