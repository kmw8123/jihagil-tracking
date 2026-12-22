"""Replay with a survey coverage prior specified at training, never receiving marker identities."""
import json
from collections import Counter
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .trust_eval import weights,load_map,pm,summary,score_walk,observe,audit,ROOT,HERE
from .recent_scans import infer
from .trust_display import replay
from .transfer_train import hashfile


def run():
    training=json.loads((ROOT/'survey-trust-fit.json').read_text('utf8'))
    file=ROOT/'survey-trust.joblib'
    if training['hash']!=hashfile(file) or training['detectors']!=hashfile(ROOT/'walking-detectors.joblib'):
        raise ValueError('Weights changed')
    trust=joblib.load(file)
    keys=('survey_calibration','survey_replay','recent_scans','trust_display')
    info={'fit':training,'modes':{},'sources':{k:hashfile(HERE/(k+'.py')) for k in keys}}
    original=json.loads((ROOT/'trust-results.json').read_text('utf8'))
    for mode in pm.MODES:
        rows=[]
        observations={'local':Counter(),'augmented':Counter()}
        for job in pm.jobs():
            d=pm.load(pm.cache(job,mode))
            screen=pm.load(pm.final_file(job,mode))['screen']
            ev=observe(job,mode,d['start'][0])
            estimates=infer(ev,d['t'],d['active'],load_map(job[0]),weights(),trust)
            views={'baseline':screen}
            for name,source,policy in [('local','local','normal'),('augmented','augmented','normal'),
                                       ('strong','augmented','strong')]:
                path=replay(screen,d['active'],d['take'],estimates[source],d['ref'].item(),policy)
                np.testing.assert_array_equal(path[:,2],screen[:,2])
                if (np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)>1.50001).any():
                    raise ValueError('Speed bound')
                if mode=='none':
                    np.testing.assert_allclose(path,screen,atol=1.e-6,rtol=0.,equal_nan=True)
                views[name]=path
            rows.append(score_walk(job,d,views))
            for k,a in audit(job,d,views,estimates).items():
                observations[k].update(a)
        overall=summary(rows)
        base=original['modes'][mode]
        if overall['baseline']!=base['scores']['baseline']:raise ValueError('Reference mismatch')
        for k,q in observations.items():
            if q['correct']!=base['calibration'][k]['correct'] or q['available']!=base['calibration'][k]['available']:
                raise ValueError('Must compare identical candidates')
            q['brier']=q['brier_sum']/q['available'] if q['available'] else None
        h=summary([r for r in rows if r[0][0] in ('2018','2019')])
        info['modes'][mode]=dict(scores=overall,calibration=observations,hand_protocol=h)
        print(mode,flush=True)
        for key,v in overall.items():
            print(key,v['pass3'],v['pass5'],v['changes_joint'],v['vs_baseline']['5m'],flush=True)
        print(dict(observations['augmented']),flush=True)
    (ROOT/'survey-trust-results.json').write_text(json.dumps(info,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
