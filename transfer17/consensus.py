"""Transfer the frozen heading consensus. 2017 training maps and validation only."""
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from .run import (read_local,geometry,field,segments,encode,channels,infer,variants,trials,
    evaluate,tables,COUNTS,checksum,ROOT,verify,HERE)
from corridor_axis.consensus import estimates

def one(site):
    training=[(x['POSI'],x['PRES']) for _,x in read_local('train',site)]
    g,links,_=geometry(training)
    axis=field(g,segments([y for y,p in training],g['origin']))
    rows=[]
    for name,r in read_local('validation',site):
        y=r.pop('POSI')
        s=y[0].copy()
        a=r.pop('AHRS')
        o=encode(r,s[0])
        d=channels(r,o,s,g,a)
        d['floor']=infer(r,o,s,g,a)
        direct=variants(o,d,a)[0]['direct']
        if not d['valid'].any():
            # With no gyroscope all three outputs are missing at every frame.
            # This shortcut is algebraically identical to the full invalid mask.
            z={k:np.full((len(o['t']),3),np.nan) for k in ('base','fused','tapered')}
        else:
            q=estimates((d,direct),g,links,s,axis)
            z={k:trials(p,o,d,s,a)['motion'] for k,p in q.items()}
        results={k:evaluate(o['t'],p,y,g['origin']) for k,p in z.items()}
        allrows=np.ones(len(y)-1,bool)
        fl=np.diff(y[:,3])
        masks={'all':allrows,site:allrows,'change':fl!=0,'later':y[1:,0]-s[0]>60}
        if len(r['GYRO']):
            masks['gyro']=allrows
            if len(g['levels'])>1 and len(r['PRES']) and len(a):
                masks['multilevel_equipped']=allrows
                masks['equipped_change']=fl!=0
        rows.append((masks,results))
    return rows

def manifest():
    return {k:checksum(ROOT/k) for k in ('transfer17/run.py','transfer17/validation.json',
                'transfer17/consensus.py','corridor_axis/consensus.py','corridor_axis/fusion_lock.json')}

if __name__=='__main__':
    verify(HERE/'fusion_lock.json',manifest())
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[r for values in pool.map(one,COUNTS['train']) for r in values]
    ref=json.loads((HERE/'validation.json').read_text())['results']
    res={}
    for key in sorted(set().union(*(m for m,v in rows))):
        subset=[(m[key],v) for m,v in rows if key in m and m[key].any()]
        r={k:tables(np.vstack([v[k][s] for s,v in subset])) for k in rows[0][1]}
        assert r['base']==ref[key]['default']
        res[key]=r
        print(key,[(k,q['pass5'],q['pass3'],q['p90_m']) for k,q in r.items()])
    verify(HERE/'fusion.json',res)
