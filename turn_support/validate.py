"""Replay frozen ramp display, then open only development markers."""
from collections import Counter
import json
import numpy as np
from gap_control.prepare import score,package,paired
from .audit import observe,source,clock,cases,heading,ROOT,HERE,checksum,verify,jobs,MODES
from .lag import apply


def one(job,mode,correction):
    d,s,z=observe(job,mode)
    age=heading(d['active'])[0]
    paths=dict(prior=s,**correction(s,d['active'],z,d['ref'].item()))
    costs={}
    for k,view in paths.items():
        np.testing.assert_array_equal(view[:,2],s[:,2])
        dz=np.diff(view[:,0]+1j*view[:,1])
        if (abs(dz)>1.50001).any():raise ValueError('Excessive movement')
        slow=abs(d['active'][1:])<.2
        costs[k]=Counter(moving_slow=int(slow.sum()),large_when_slow=int((abs(dz[slow])>1.).sum()),
                         accel_over_1m=int((abs(np.diff(dz))>1.).sum()),ticks=len(s))
    r=score(job,d,paths)
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    i,_=clock(d,y)
    for k,t in cases(age[i]).items():
        if k!='all':r[0][3][k]=t
    return r,costs


def run(correction=apply):
    base=json.loads((ROOT/'route_lattice/joint.json').read_text('utf8'))
    out={}
    for mode in MODES:
        data=[]
        costs={}
        for job in jobs():
            row,counts=one(job,mode,correction)
            data.append(row)
            for k,c in counts.items():costs.setdefault(k,Counter()).update(c)
        r=package(data)
        r['routes']=paired(data)
        r['costs']=costs
        expected='ramp_floor' if mode=='full' else 'ramp'
        for loc,t in r['scores'].items():
            for k in ('pass5','pass3','references','floor_count','changes_joint','p90_m'):
                assert base[mode]['scores'][loc][expected][k]==t['prior'][k]
        assert r['motion']['prior']==base[mode]['motion'][expected]
        for k,s in r['scores']['all'].items():
            print(mode,k,*[s[a] for a in ('pass5','pass3','gain','loss','changes_joint','p90_m')],
                  *[r['by_group'][n][k]['pass5'] for n in ('turn','after','rest')],
                  r['motion'][k]['ratio'],r['motion'][k]['reverse_pct'],costs[k]['accel_over_1m'],flush=True)
        out[mode]=r
    return out


if __name__=='__main__':
    verify(HERE/'validation.json',run())
