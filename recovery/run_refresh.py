"""Consistent retrospective preset. Release tests must be closed before replay."""
from .drift import records
from .refresh import refreshed as hybrid
import json,numpy as np
from tracking.evaluate import evaluate,metrics
from tracking.source import YEAR,TARGET,SITE,ROOT,dump,sha

def main():
    if not (TARGET/'test.json').exists():raise ValueError('Historical results required')
    if YEAR=='2020':
        from library.eval import get_geo
        geo=get_geo(False,True)
    else:geo=dict(np.load(SITE/'map.npz'))
    model=dict(np.load(ROOT/'models/ipin2025/speed.npz'))
    for part in ['validation','replay']:
        sessions=[];err={}
        for name,r,y,o in records(part):
            paths,sw=hybrid(r,o,y[0],geo,model)
            stats={}
            for k,path in paths.items():
                path[~o['valid']]=np.nan
                e=evaluate(o['t'],path,y,geo['origin'])
                err.setdefault(k,[]).append(e)
                stats[k]=metrics(e)
            sessions.append(dict(name=name,changes=sw,metrics=stats))
        summary={k:metrics(np.vstack(v)) for k,v in err.items()}
        dump(ROOT/'recovery'/(YEAR+'_'+part+'_refresh.json'),dict(summary=summary,sessions=sessions))
        print(YEAR,part,{k:(v['joint'],v['median_m']) for k,v in summary.items()},flush=True)
if __name__=='__main__':main()
