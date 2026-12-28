from itertools import product
import numpy as np
from .run import HERE,CONDS,p

def mean(doc,k,m):
    return np.mean([v[m] for v in doc['metrics'][k].values()])
def differences(doc):
    out={}
    for j,name in enumerate(('ink','axis','redraw')):
        pairs=[]
        for a,b in product('01',repeat=2):
            k=[a,b]
            k.insert(j,'0')
            off=''.join(k)
            k[j]='1'
            on=''.join(k)
            diff={}
            for m in ('hit5','hit3','median_m'):
                diff[m]=round(float(mean(doc,on,m)-mean(doc,off,m)),4)
            pairs.append(dict(off=off,on=on,delta=diff))
        out[name]=dict(pairs=pairs,average={m:round(float(np.mean([q['delta'][m] for q in pairs])),4)
             for m in ('hit5','hit3','median_m')})
    return out

def run():
    doc=p.read(HERE/'result.json')
    summary={k:{m:round(float(mean(doc,k,m)),4) for m in ('hit5','hit3','floor','median_m','limited','low_ess','ticks','first_minute5')} for k in CONDS}
    d=dict(source={k:p.sha(HERE/k) for k in ('result.json','contrast.py')},summary=summary,effects=differences(doc))
    p.src.save_json(HERE/'contrast.json',d)
    for k,v in doc['reference'].items():print(k,v['hit5'],v['hit3'],v['median_m'],v['floor'])
    for k,v in summary.items():print(k,*v.values())
    for k,v in d['effects'].items():print(k,v['average'])
if __name__=='__main__':run()
