"""Fixed field preset on all historical scoring sessions. No per-site winner selection."""
from .drift import records
from .service import infer
from tracking.source import YEAR,TARGET,SITE,ROOT,dump,sha
from tracking.evaluate import evaluate,metrics
import numpy as np
import json

def compare():
    if not (TARGET/'test.json').exists():raise ValueError("Historical replay only")
    if YEAR=="2020":
        from library.eval import get_geo
        geo=get_geo(False,True)
    else:geo=dict(np.load(SITE/'map.npz'))
    weights=ROOT/'models/ipin2025/speed.npz'
    model=dict(np.load(weights))
    allrows=[]; sessions=[]; subgroup={True:[],False:[]}
    for _,r,y,o in records("replay"):
        path=infer(r,o,y[0],geo,model)
        path[~o['valid']]=np.nan
        rows=evaluate(o["t"],path,y,geo["origin"])
        allrows.append(rows)
        pressure=bool(np.isfinite(o["p"][0]))
        subgroup[pressure].append(rows)
        sessions.append(dict(barometer=pressure,metrics=metrics(rows)))
    summary=metrics(np.vstack(allrows))
    data=dict(year=YEAR,scope='regression_only',summary=summary,sessions=sessions,
              by_pressure={str(k):metrics(np.vstack(v)) for k,v in subgroup.items() if v},
              speed_sha256=sha(weights),floor_sha256=sha(ROOT/'floors/linear_2022.json'))
    dump(ROOT/'recovery'/(YEAR+'_field.json'),data)
    print(YEAR,summary)
if __name__=='__main__':compare()
