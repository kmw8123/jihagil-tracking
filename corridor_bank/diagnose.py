"""After prediction, explain residuals with measured marks. Never pass them to the tracker."""
import json
import numpy as np
from route_vote.audit import clock,source
from signal_match.score import grade,success
from signal_gaps.measure import sequence
from .prepare import local,load,jobs,HERE,ROOT,verify,checksum
from .hypotheses import collect
from .network import infer


def one(job):
    d=load(local(job))
    r=load(local(job,'refine'))
    aliases=('prior','net','bank','combined')
    _,_,s,m,_=grade(job,d,{k:r[k] for k in aliases})
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    i,true=clock(d,y)
    flags=sequence(s['combined'][:,0],s['combined'][:,1]==1,y[1:,0])
    old,new=success(s['prior']),success(s['combined'])
    same=flags['same']
    err=flags['err']
    m.update(same=same,xy_only=same&~new,floor_only=~same&(err<=5.),both=~same&(err>5.),
             previous_new_xy_miss=flags['prev_bad'],after=flags['next_joint'],
             gained=new&~old,lost=old&~new,hand_protocol=np.full(len(i),job[0] in ('2018','2019')),
             flexible=np.full(len(i),job[0] in ('2022','2025')),backup=r['take'][i],
             same_after_change=m['change']&same,
             near=(err>5)&(err<=7.),medium=(err>7)&(err<=15.),far=err>15.)
    # Determine whether a good alternative even existed within the scorer's set.
    net=load(HERE/'model.npz')
    available=[]
    support=[]
    offset=0
    for idx,(z,mask,x) in collect(dict(d,v=d['delta']),d['pts'],r['p'],i):
        close=abs(z-true[offset:offset+len(idx),None])<=5.
        available.extend(np.any(mask&close,axis=1))
        support.extend((infer(x,mask,net)*close).sum(1))
        offset+=len(idx)
    m['possible']=np.array(available)
    m['mass']=np.array(support)>=.5
    return job[0],s,m,flags['streak']


def counts(rows):
    scores={k:np.vstack([s[k] for _,s,_,_ in rows]) for k in rows[0][1]}
    masks={k:np.concatenate([m[k] for _,_,m,_ in rows]) for k in rows[0][2]}
    def group(g):
        return dict(n=int(g.sum()),**{k:int(success(v)[g].sum()) for k,v in scores.items()},
            floor=int(masks['same'][g].sum()),xy_only=int(masks['xy_only'][g].sum()),
            floor_only=int(masks['floor_only'][g].sum()),both=int(masks['both'][g].sum()),
            gain=int(masks['gained'][g].sum()),loss=int(masks['lost'][g].sum()))
    result={k:group(masks[k]) for k in ('all','change','after_change','later','unseen_pair','seen_pair',
         'unregistered','missing_pressure','previous_xy_miss','previous_new_xy_miss','hand_protocol',
         'flexible','backup','gained','lost')}
    failure=masks['xy_only']
    result['remaining']={k:int((failure&masks[k]).sum()) for k in ('near','medium','far','change','after',
            'previous_new_xy_miss','possible','mass','backup','unseen_pair')}
    result['remaining']['max_consecutive_xy_errors']=int(max(r[3].max() for r in rows))
    return result


def lock():
    return {k:checksum(ROOT/k) for k in ('corridor_bank/diagnose.py','corridor_bank/combined.json',
             'corridor_bank/combined_lock.json','signal_gaps/measure.py','signal_match/score.py')}


if __name__=='__main__':
    verify(HERE/'diagnose_lock.json',lock())
    rows=[one(job) for job in jobs()]
    out={'all':counts(rows)}
    for yr in sorted(set(row[0] for row in rows)):
        out[yr]=counts([row for row in rows if row[0]==yr])
    check=json.loads((HERE/'combined.json').read_text('utf8'))
    for yr,g in out.items():
        assert g['all']['combined']==check['scores'][yr]['combined']['pass5']
    verify(HERE/'diagnostic.json',out)
    for k in ('all','change','missing_pressure','unseen_pair','hand_protocol','remaining'):
        print(k,out['all'][k])
