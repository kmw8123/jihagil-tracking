"""Retrospective only. Never imported for fitting, model choice or prediction."""
import json, hashlib, os
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from heldout_sources.ipin2017 import building_of
from tracking.train import xy
from tracking.evaluate import evaluate

BASE=Path(__file__).resolve().parent
CACHE=Path(os.getenv('JIHAGIL_DATA',BASE.parents[1]/'station-guide/research/tracking-95-cache'))
DISPLAY=Path(os.environ['LOCALAPPDATA'])/'Jihagil'/'temporal-vote-v1'

def summarize(parts):
    a=np.concatenate(parts)
    dist,level,change=a.T
    ok=level>0
    present=np.isfinite(dist)
    joint=ok&(dist<=5)
    out=dict(n=len(a),hit5=int(joint.sum()),hit3=int((ok&(dist<=3)).sum()),
         xy_only=int((ok&(dist>5)).sum()),level_only=int((~ok&(dist<=5)).sum()),
         both=int((~ok&present&(dist>5)).sum()),missing=int((~present).sum()),
         change=int(change.sum()),change5=int((joint&(change==1)).sum()))
    assert sum(out[k] for k in ['hit5','xy_only','level_only','both','missing'])==out['n']
    return out

def report(mode,years):
    parts=defaultdict(list)
    hashes=json.loads((DISPLAY/'index.json').read_text())
    for yr in years:
        site=(CACHE/'heldout_sources' if yr in ('2017','2018') else CACHE)/yr
        for s in (('CAR','UJITI','UJIUB') if yr=='2017' else (yr,)):
            def paths(p):
                return [f for f in sorted((site/p).glob(p+'-*.npz')) if yr!='2017' or building_of(f.stem)==s]
            tr=np.vstack([np.load(f,allow_pickle=False)['POSI'] for f in paths('train')])
            for i,src in enumerate(paths('validation')):
                f=DISPLAY/f'screen-{mode}-{s}-{i}.npz'
                assert hashlib.sha256(f.read_bytes()).hexdigest()==hashes[f.name]
                with np.load(src) as x, np.load(f) as q:
                    y=x['POSI']
                    e=evaluate(q['t'],q['cautious'],y,q['origin'])
                    near=np.full(len(e),np.inf)
                    for lev in np.unique(y[1:,3]):
                        ref=tr[tr[:,3]==lev]
                        sel=y[1:,3]==lev
                        if len(ref):
                            near[sel]=cKDTree(xy(ref,q['origin'])).query(xy(y[1:][sel],q['origin']))[0]
                    age=y[1:,0]-y[0,0]
                    for k in ['all',s,'pressure' if len(x['PRES']) else 'no_pressure',
                              'gyro' if len(x['GYRO']) else 'no_gyro']:
                        parts[k].append(e)
                    for k,sel in [('first_minute',age<=60),('1to5min',(age>60)&(age<=300)),
                              ('after5min',age>300),('transition',e[:,2]==1),('stable',e[:,2]==0),
                              ('train_marker_1m',near<=1),('train_marker_gt5m',near>5),
                              ('train_marker_1to5m',(near>1)&(near<=5))]:
                        parts[k].append(e[sel])
    out={k:summarize(v) for k,v in parts.items()}
    return out

if __name__=='__main__':
    a=report('research',('2018','2019','2020','2022','2025'))
    b=report('external',('2017',))
    assert (a['all']['hit5'],b['all']['hit5'],b['all']['n'])==(663,452,607)
    print(json.dumps(dict(research=a,external=b),indent=2))
    (BASE/'historical.json').write_text(json.dumps(dict(research=a,external=b),indent=2)+'\n',encoding='utf8')
