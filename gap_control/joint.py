"""Test observed trigger and agreement rules with the frozen adaptive horizontal controller."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import json
from level_evidence.continuity.evidence import observe
from level_evidence.continuity.policy import FIELDS
from floor_interplay.validate import switches
from .prepare import jobs,load,cache,HERE,ROOT,checksum,verify,score,package,paired,save
from .online import frames
from .connector import Connector,levels

KEYS=('original','continue','supported','moving')
HORIZONTAL='selective'


def result(job):
    p=cache(job,'full')
    return p.with_name(p.stem+'-joint.npz')


def one(job):
    d=load(cache(job,'full'))
    base=d['view']
    screen=load(frames(job,'full'))[HORIZONTAL]
    valid=job[0]=='2022' and not bool(d['pressure'])
    outputs=dict(prior=base,horizontal=screen)
    if valid:
        row=observe(job,d,screen)
        for k in KEYS:outputs[k]=np.c_[screen[:,:2],levels(row,k)]
        m=Connector('continue')
        path=np.array([m.step({k:row[k][i] for k in FIELDS}) for i in range(len(screen))])
        np.testing.assert_array_equal(path,outputs['continue'][:,2])
    else:
        for k in KEYS:outputs[k]=screen.copy()
    save(result(job),**outputs)
    extras={k:[*switches(p[:,2]),int((p[:,2]!=base[:,2]).sum())] for k,p in outputs.items()}
    return score(job,d,outputs),extras,len(screen) if valid else 0


def summarize(rows):
    data=[s for s,*_ in rows]
    r=package(data)
    r['routes']=paired(data)
    r['live_ticks']=sum(t for _,_,t in rows)
    r['floor_cost']={k:dict(zip(('switches','returns','edited'),
                map(int,sum(np.array(c[k]) for _,c,_ in rows)),strict=True)) for k in rows[0][1]}
    ref=json.loads((HERE/'online.json').read_text('utf8'))['full']
    for yr,table in r['scores'].items():
        assert table['horizontal']==ref['scores'][yr][HORIZONTAL]
    for k,s in r['scores']['all'].items():
        print(k,*[s[a] for a in ('pass5','pass3','floor_count','changes_joint','gain','loss')],
              r['floor_cost'][k],flush=True)
    return r


def lock():
    return {n:checksum(ROOT/n) for n in ('gap_control/connector.py','gap_control/joint.py',
        'gap_control/online.json','gap_control/online_lock.json','gap_control/PHASE3.md',
        'level_evidence/continuity/guard_lock.json','level_evidence/continuity/guard.json',
        'level_evidence/continuity/consensus.json','level_evidence/continuity/evidence.py')}


if __name__=='__main__':
    verify(HERE/'joint_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(one,jobs()))
    verify(HERE/'joint.json',summarize(rows))
