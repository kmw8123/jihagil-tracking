"""Train once before visiting development data. Persist only counts and model fingerprints."""
from collections import defaultdict
from hashlib import sha256
import json
import numpy as np
import sklearn

from carry_cap.records import walks,require
from .fit import (HERE,ROOT,METHODS,Split,fit,weights,forecasts,fingerprint)
from .metrics import record,summary,macro,WIDTHS

OUT = HERE/'aggregate.json'


def source():
    keys = ('PLAN.md fit.py metrics.py experiment.py ../carry_cap/records.py ../carry_cap/study.py '
            '../carry_cap/aggregate.json ../carry/fetch.py ../carry_evidence/manifest.json '
            '../carry_evidence/results.json ../carry_evidence/running.py ../tracking/motion.py '
            '../tracking/attitude.py ../run_motion/source.py ../run_motion/lock.json '
            '../carry_field/study.py ../axis_carry/study.py').split()
    return {k:sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for k in keys}


def replay(w,frozen,model):
    p,axis,valid = forecasts(w.acc,w.gyro,frozen,model)
    mid = len(axis)*.25
    a,b,ok = forecasts(w.acc[w.acc[:,0]<=mid],w.gyro[w.gyro[:,0]<=mid],frozen,model)
    np.testing.assert_array_equal(valid[:len(ok)],ok)
    np.testing.assert_allclose(axis[:len(b)],b,atol=1.e-8,rtol=0.)
    for name in METHODS:
        np.testing.assert_allclose(p[name][:len(b)],a[name],atol=1.e-8,rtol=0.)
    # Reference grid and the optional launch direction are read only after prediction.
    xy,use,_ = w.grid()
    n = len(use)
    require(len(axis)>=n and valid[:n].all(),'Missing sensor tick in development')
    return record(xy,use,axis[:n],{k:v[:n] for k,v in p.items()})


def compute():
    before = source()
    frozen = weights()
    split = Split()
    net,training = fit(frozen,split)
    print('Training frozen',dict(training['counts']),flush=True)
    people = defaultdict(set)
    results = defaultdict(lambda:defaultdict(list))
    for i,w in enumerate(walks(),1):
        split.check(w,False)
        people[w.dataset].add(w.person)
        results[w.dataset][w.mode].append(replay(w,frozen,net))
        if i%10==0:
            print('Checked',i,flush=True)
    require(all(fingerprint(net[k])==v for k,v in training['fingerprints'].items()),'Model drift')
    groups = {ds:{mode:summary(rows) for mode,rows in part.items()} for ds,part in results.items()}
    return dict(training=training,groups=groups,people={k:len(p) for k,p in people.items()},
                macro=macro(groups),source=before,sklearn=sklearn.__version__,numpy=np.__version__)


def verify(doc):
    require(doc['source']==source(),'Source drift')
    old = json.loads((ROOT/'carry_cap/aggregate.json').read_text('utf8'))['groups']
    info = doc['training']
    require(info['counts']==dict(WU_ticks=16679,WU_valid=16679,WU_records=73,Tyrex_ticks=478,
                                  Tyrex_valid=463,Tyrex_records=2) and info['people']==9,
            'Changed training data')
    require(set(info['fingerprints'])=={'wu_only','joint'} and
            len(set(info['fingerprints'].values()))==2 and
            all(len(v)==64 for v in info['fingerprints'].values()),'Missing model hash')
    require(doc['people']==dict(WU=2,Tyrex=1,OxIOD=1) and old.keys()==doc['groups'].keys(),
            'Unexpected development roles')
    for ds,modes in doc['groups'].items():
        prior = old[ds]['modes']
        require(prior.keys()==modes.keys(),'Changed modes')
        for name,r in modes.items():
            p = prior[name]['primary']
            count = r['records']
            require(count==prior[name]['records'] and 0<=r['with_launch']<=count,
                    'Changed record count')
            a = r['windows']['1']
            control = a['models']['ipin']
            prev = p['imu']['paired']
            require(a['n']==p['optical']['n'] and a['excluded']==p['optical']['excluded']
                    and a['true_net_m']==prev['mean_optical_m']
                    and control['estimate_m']==prev['mean_pred_m']
                    and control['mae_m']==prev['mae_m'] and control['bias_m']==prev['bias_m'],
                    'IPIN control or optical coverage changed')
            require(set(r['windows'])==set(map(str,WIDTHS)),'Changed durations')
            for width,m in r['windows'].items():
                require(0<m['n']<=m['n']+m['excluded']<=p['ticks']//int(width)
                        and 0<=m['vector_n']<=m['vector_n']+m['vector_excluded']
                            <=(p['ticks']-r['vector_prefix_ticks'])//int(width)
                        and set(m['models'])==set(METHODS),'Scoring coverage')
                for v in m['models'].values():
                    require(abs(v['bias_m']-v['distance_sum_bias_m']+v['cancellation_bias_m'])<2.e-6
                            and abs(v['bias_m'])<=v['mae_m']+1.e-6,'Incorrect signed bias')
                    if width=='1':
                        require(v['cancellation_bias_m']==0 and v['mae_true_distance_m']==0
                                and v['mae_true_axis_m']==v['mae_m'],'Unexpected cancellation')
                    if m['vector_n']:
                        require(v['vector_size_mse']>=0 and v['vector_angle_mse']>=0 and
                                v['vector_mae_m']**2<=v['vector_size_mse']+v['vector_angle_mse']+2.e-5,
                                'Bad vector diagnostic')
    require(doc['macro']==macro(doc['groups']),'Aggregate drift')


def main():
    doc = compute()
    verify(doc)
    if OUT.exists():
        require(json.loads(OUT.read_text('utf8'))==doc,'Changed result')
    else:
        with OUT.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,allow_nan=False,indent=1)
            f.write('\n')
    print('Verified all splits and signed decompositions')


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
