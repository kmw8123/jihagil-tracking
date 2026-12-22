"""Replay every frame and only then read markers. No candidate can change the floor."""
from collections import Counter
import json
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .advantage_train import MODEL,source,HERE,ARMS
from .advantage import decide,render,STEP
from .glide import glide
from .timing import pm,summary,score_walk,read,hashfile,ROOT,load

POLICIES=('balanced','cautious','open')


def smoothness(w,view):
    np.testing.assert_array_equal(view[:,2],w['screen'][:,2])
    v=np.diff(view[:,0]+1j*view[:,1])
    a,b=v[:-1],v[1:]
    ok=(abs(a)>.25)&(abs(b)>.25)
    reverse=ok&((a*b.conjugate()).real<-.5*abs(a)*abs(b))
    if (abs(v)>STEP+1.e-5).any():
        raise ValueError('Speed cap')
    shift=np.linalg.norm(view[:,:2]-w['screen'][:,:2],axis=1)
    return Counter(ticks=len(view),changed=int((shift>1.e-5).sum()),
                   pairs=int(ok.sum()),reverse=int(reverse.sum()),
                   low_motion_jump=int(((abs(w['active'][1:])<.2)&(abs(v)>1.)).sum()))


def replay(w,models,control):
    views={'baseline':w['screen']}
    a,g=decide(w,models)
    # With two callbacks required in 16 s, no action should fire.
    if control and np.isfinite(g).any():
        raise ValueError('Insufficient radio did not block action')
    for key in (*POLICIES,'glide'):
        views[key]=glide(w,a,g) if key=='glide' else render(w['screen'],a,g,key)
        if control:
            np.testing.assert_allclose(views[key],w['screen'],rtol=0.,atol=1.e-6)
    return views


def main():
    signature=read('timing')
    baseline=read('station-transfer')
    cfg=read('advantage-fit')
    if (cfg['source']!=source() or cfg['weights']!=hashfile(MODEL)
        or cfg['signal_models']!=baseline['score_models']):
        raise ValueError('Change after fit')
    models=joblib.load(MODEL)
    members=[models[key] for key in ARMS]
    record=dict(credit='NIA AI Hub 71420 Gangnam and DDP plus IPIN development',
                training=cfg,diagnostics=read('timing-audit'),modes={})
    files=('advantage_eval','timing','timing_audit','glide')
    sig={name:hashfile(HERE/(name+'.py')) for name in files}
    for mode in pm.MODES:
        rows=[]
        totals={n:Counter() for n in ('baseline',*POLICIES,'glide')}
        for job in pm.jobs():
            w=load(job,mode,signature)
            views=replay(w,members,mode!='full')
            for key,s in views.items():
                totals[key].update(smoothness(w,s))
            d=pm.load(pm.cache(job,mode))
            rows.append(score_walk(job,d,views))
        scores=summary(rows)
        hands=summary([r for r in rows if r[0][0] in ('2018','2019')])
        for field,observed in (('scores',scores),('hand_protocol',hands)):
            ref=baseline['modes'][mode][field]['stations_only']
            for k,value in ref.items():
                if k!='vs_baseline' and value!=observed['baseline'][k]:
                    raise ValueError('Different control')
        record['modes'][mode]=dict(scores=scores,hand_protocol=hands,motion=totals)
        for key,v in scores.items():
            print(mode,key,v['pass3'],v['pass5'],v['changes_joint'],
                v['p90_m'],v['vs_baseline']['5m'],dict(totals[key]),flush=True)
    if cfg['source']!=source() or any(hashfile(HERE/(n+'.py'))!=s for n,s in sig.items()):
        raise ValueError('Source changed')
    record['source']=sig
    (ROOT/'advantage-eval.json').write_text(json.dumps(record,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
