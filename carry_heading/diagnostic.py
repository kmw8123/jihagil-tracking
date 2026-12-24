"""Post-score decomposition on the frozen development outputs, never used in prediction."""
from collections import defaultdict
import json

import numpy as np

from carry_cap.records import walks,require
from carry_cap.study import Unique
from .experiment import OUTPUT,verify
from .training import HERE,WEIGHTS,CLOCKS,reference,hashes,freeze
from .model import infer,sensors

FILE = HERE/'diagnostic.json'


def source():
    return hashes('DIAGNOSTIC.md diagnostic.py aggregate.json weights.json')


def components(estimate,truth):
    require(estimate.shape==truth.shape and estimate.ndim==1 and len(estimate)>0 and
            (abs(truth)>0.).all() and np.allclose(abs(estimate),1.,atol=1.e-8,rtol=0.),
            'Bad heading interval')
    z = estimate*(truth/abs(truth)).conj()
    mean = z.mean()
    spread = 2.*max(0.,1.-abs(mean))
    offset = 2.*max(0.,abs(mean)-mean.real)
    total = (abs(z-1.)**2).mean()
    require(abs(total-offset-spread)<1.e-8,'Heading decomposition')
    return np.array([len(z),np.abs(np.angle(z,deg=True)).mean(),abs(np.angle(mean,deg=True)),
                     spread,offset,total])


def combine(rows):
    x = np.vstack(rows)
    q = np.average(x[:,1:],axis=0,weights=x[:,0])
    return dict(n=int(x[:,0].sum()),mae_deg=round(float(q[0]),5),
                offset_deg=round(float(q[1]),5),spread=round(float(q[2]),7),
                offset=round(float(q[3]),7),total=round(float(q[4]),7))


def check(doc):
    old = json.loads(OUTPUT.read_text('utf8'))
    verify(old)
    require(source()==doc['source'] and old['groups'].keys()==doc['groups'].keys(),'Changed diagnostic')
    for ds,modes in old['groups'].items():
        require(modes.keys()==doc['groups'][ds].keys(),'Changed modes')
        for mode,prior in modes.items():
            for clock in CLOCKS:
                for key in ('raw','corrected'):
                    r = doc['groups'][ds][mode][clock][key]
                    a = prior[clock]['angles'][key]['angle']
                    require((r['n'],r['mae_deg'])==(a['n'],a['stats']['mae'])
                            and abs(r['spread']+r['offset']-r['total'])<2.e-7,
                            'Not the frozen heading output')


def main():
    params = json.loads(WEIGHTS.read_text('utf8'))['models']
    seen = Unique()
    parts = defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:defaultdict(list))))
    for w in walks():
        seen.add(w)
        start,phase,truth = reference(w)
        obs = sensors(w.acc,w.gyro,start)
        for k,s in obs.items():
            d,ok = truth[k]
            i = s['start']
            active = ok[i:] & (abs(d[i:])>=.5/s['hz'])
            if not active.any():
                continue
            candidates = dict(raw=s['axis'][i:],corrected=infer(s,params[k])['axis'])
            for name,axis in candidates.items():
                part = components(axis[:len(active)][active]*phase,d[i:][active])
                parts[w.dataset][w.mode][k][name].append(part)
    groups = {ds:{mode:{clock:{name:combine(values) for name,values in records.items()}
                  for clock,records in clocks.items()} for mode,clocks in modes.items()}
              for ds,modes in parts.items()}
    doc = dict(source=source(),groups=groups)
    check(doc)
    freeze(FILE,doc)
    print('Verified diagnostic counts and angles')


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
