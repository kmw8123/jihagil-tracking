"""Compare held-route confidence to both fixed blending and the published screen."""
from collections import Counter
from functools import lru_cache
import json
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from passage_match import selection as pm
from .importer import ROOT
from .transfer_train import hashfile
from .transfer_fusion import load_map,weights
from .transfer_data import observe
from .transfer_eval import summary,score_walk,HERE,REF
from .trust_display import replay
from .recent_scans import infer


@lru_cache(maxsize=1)
def trained():
    info=json.loads((ROOT/'trust-training.json').read_text('utf8'))
    f=ROOT/'walking-trust.joblib'
    if hashfile(f)!=info['hash'] or hashfile(ROOT/'walking-detectors.joblib')!=info['detectors']:
        raise ValueError('Model mismatch')
    return joblib.load(f)


def predict(job,mode):
    d=pm.load(pm.cache(job,mode))
    b=pm.load(pm.final_file(job,mode))['screen']
    ev=observe(job,mode,d['start'][0])
    pred=infer(ev,d['t'],d['active'],load_map(job[0]),weights(),trained())
    views={'baseline':b}
    for name,source,policy in [('fixed','augmented','fixed'),('local','local','normal'),
                               ('augmented','augmented','normal'),('strong','augmented','strong')]:
        x=replay(b,d['active'],d['take'],pred[source],d['ref'].item(),policy)
        np.testing.assert_array_equal(x[:,2],b[:,2])
        if (np.linalg.norm(np.diff(x[:,:2],axis=0),axis=1)>1.50001).any():
            raise ValueError('Display cap exceeded')
        if mode=='none':
            np.testing.assert_allclose(x,b,atol=1.e-6,rtol=0.,equal_nan=True)
        views[name]=x
    return d,views,pred


def audit(job,d,view,pred):
    with np.load(pm.source(job),allow_pickle=False) as f:
        y=f['POSI']
    idx,truth=pm.clock(d,y)
    level=y[1:,3]
    s=view['baseline'][idx]
    base_hit=(s[:,2]==level)&(abs(s[:,0]+1j*s[:,1]-truth)<=5.)
    results={}
    for k,(z,f,p,good) in pred.items():
        success=(f[idx]==level)&(abs(z[idx]-truth)<=5.)
        hit=success[good[idx]]
        prob=p[idx][good[idx]]
        q=Counter(n=len(idx),available=int(good[idx].sum()),correct=int(success.sum()),
                  old_fail_radio_hit=int((~base_hit&success).sum()),
                  old_fail_radio_hit_xy=int((~base_hit&success&(s[:,2]==level)).sum()),
                  old_hit_radio_fail=int((base_hit&good[idx]&~success).sum()),
                  brier_sum=float(np.sum((prob-hit)**2)))
        for a,b in ((0,.55),(.55,.70),(.70,.85),(.85,1.01)):
            ix=(prob>=a)&(prob<b)
            q[f'{a}_n']=int(ix.sum())
            q[f'{a}_correct']=int(hit[ix].sum())
            q[f'{a}_score_sum']=float(prob[ix].sum())
        results[k]=q
    return results


def main():
    info=json.loads((ROOT/'trust-training.json').read_text('utf8'))
    sources=['trust_eval','trust_train','recent_scans','trust_display','reach']
    hashes={k:hashfile(HERE/(k+'.py')) for k in sources}
    result={'training':info,'sources':hashes,'modes':{}}
    for mode in pm.MODES:
        rows=[]
        calibration={'local':Counter(),'augmented':Counter()}
        shifts=Counter()
        for job in pm.jobs():
            d,views,pred=predict(job,mode)
            for k,v in views.items():
                shifts[k]+=int((np.linalg.norm(v[:,:2]-views['baseline'][:,:2],axis=1)>.01).sum())
            rows.append(score_walk(job,d,views))
            for k,q in audit(job,d,views,pred).items():
                calibration[k].update(q)
        stats=summary(rows)
        for k in ('references','pass5','pass3','floor_count','changes_joint'):
            if stats['baseline'][k]!=REF[mode]['scores']['all']['selected'][k]:
                raise ValueError('Baseline mismatch')
        for k,q in calibration.items():
            q['brier']=q['brier_sum']/q['available'] if q['available'] else None
        h=summary([r for r in rows if r[0][0] in ('2018','2019')])
        result['modes'][mode]={'scores':stats,'calibration':calibration,'ticks_changed':dict(shifts),
                               'hand_protocol':h}
        print(mode,'updated',shifts,flush=True)
        for k,v in stats.items():
            print(k,v['pass3'],v['pass5'],v['changes_joint'],v['vs_baseline']['5m'],flush=True)
        print(dict(calibration['augmented']),flush=True)
    if any(hashes[k]!=hashfile(HERE/(k+'.py')) for k in sources):
        raise ValueError('Source files changed')
    (ROOT/'trust-results.json').write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
