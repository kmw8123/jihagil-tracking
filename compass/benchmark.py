"""Matched real traces. All valid records and every reference except the origin."""
from collections import defaultdict
import json,sys
import numpy as np
from tracking.score import checksum
from tracking.source import ROOT,dump
from indoor24.benchmark import stats
from .features import rows, HERE
from .locate import estimate

def score(o,paths):
    t=o['t'];y=o['y'][1:]
    ix=np.searchsorted(t,y[:,0],side='right')-1
    ok=(ix>=0)&(y[:,0]-t[ix]<=.501)&o['valid'][ix]
    q=y[:,1]+1j*y[:,2]
    return {k:np.where(ok&np.isfinite(p[ix]),abs(p[ix]-q),np.inf) for k,p in paths.items()}

def digest():
    files=[*sorted(HERE.glob("*.py")),HERE/"fit.json",HERE/"velocity.npz",HERE/"PLAN.md",
      HERE/"validation.json",ROOT/"indoor24/lock.json",ROOT/"indoor24/matched.json"]
    return dict(hashes={p.relative_to(ROOT).as_posix():checksum(p) for p in files},
      selected=json.loads((HERE/"validation.json").read_text())["selected"])

def execute(part):
    assert part in ("test","validation")
    from indoor24.benchmark import lock as prior
    if prior()!=json.loads((ROOT/'indoor24/lock.json').read_text()):raise ValueError("Original lock")
    if part=='test' and digest()!=json.loads((HERE/'lock.json').read_text()):raise ValueError("Lock")
    model=dict(np.load(HERE/'velocity.npz'))
    base=dict(np.load(ROOT/'indoor24/speed.npz'))
    groups=defaultdict(lambda:defaultdict(list))
    for i,(row,o,a) in enumerate(rows(part),1):
        if not len(o['t']):raise ValueError('No time axis')
        pred=estimate(o,a,o['y'][0,1:],row,model,base)
        errors=score(o,pred)
        t=o['y'][1:,0]
        for k,e in errors.items():
            groups["all"][k].append(e)
            if row['level']<0:groups["underground"][k].append(e)
            for name,subset in [('0_10',t<=10),('10_30',(t>10)&(t<=30)),('30_60',(t>30)&(t<=60)),('60_plus',t>60)]:
                if subset.any():groups[name][k].append(e[subset])
        if i%500==0:print(part,i,flush=True)
    result={g:{k:stats(ll) for k,ll in paths.items()} for g,paths in groups.items()}
    overall=result['all']
    if part=='test':
        selected=digest()['selected']
        result["lock_sha256"]=checksum(HERE/'lock.json')
    else:selected=max(overall,key=lambda k:(overall[k]['within5'],overall[k]['within3']))
    result['selected']=selected
    target=HERE/(part+'.json')
    if target.exists():
        if json.loads(target.read_text())!=result:raise ValueError("Existing results differ")
    else:dump(target,result)
    print(selected,{k:(v['pct3'],v['pct5']) for k,v in overall.items()})
    print([(k,round(result[k][selected]['pct5'],2)) for k in groups])

if __name__=='__main__':
    part=sys.argv[1]
    if part=='freeze':
        dest=HERE/'lock.json'
        if dest.exists():raise ValueError('Frozen')
        dump(dest,digest())
    else:execute(part)
