"""Matched train-only controls for local and directed candidate sets."""
import json
import sys
from collections import Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn import __version__
from threadpoolctl import threadpool_limits
from survey_mix import survey as sv
from survey_mix.fit import serialize
from future_risk import held,trees
from . import trace,features as ft,read,save,stamp,check,SITES,HERE,digest


def version():
    return stamp('PLAN.md __init__.py fit.py features.py trace.py ../future_risk/held.py '
       '../future_risk/held.json ../future_risk/trees.py ../survey_mix/survey.py ../survey_mix/survey.json '
       '../survey_mix/fit.py ../history_rank/survey.py ../history_rank/survey.json ../history_rank/estimator.py '
       '../signal_sequence/prepare.py ../signal_sequence/train.py ../sequence_match/samples.py '
       '../route_transfer/online.py ../corridor_bank/crossfit.py ../aihub71420/advantage_data.py')


def samples(mode):
    radio=mode=='research'
    idx=held.ready()
    cache=sv.ready() if radio else sv.sv.ready()
    files=sv.rt.p.ready()
    stats={}
    records=[]
    for site in SITES:
        rows=sv.rt.p.train(site,files)
        encoded=[trace.encode(w) for w in rows]
        split=sv.folds if radio else sv.rt.split.split_indices
        count=Counter()
        seen=set()
        for fold,ref,test in split([w['mark'] for w in rows]):
            check(set(test).isdisjoint(seen) and set(ref).isdisjoint(test)
                  and set(test)|set(ref)==set(range(len(rows))),'Training overlap')
            atlas=trace.Atlas([encoded[i] for i in ref])
            for i0 in test:
                i=int(i0)
                w=rows[i]
                h=sv.load(site,i,cache) if radio else sv.sv.load(site,i,cache['files'])
                old=held.load(site,i,idx)
                check(int(h['fold'].item())==fold,'Wrong survey')
                np.testing.assert_array_equal(w['t'],old['t'])
                for k in ('t','v'):
                    np.testing.assert_array_equal(w[k],h[k])
                a=dict(s=h[mode+'_s'],v=h['v'],t=h['t'],z=h[mode+'_z'],score=h[mode+'_q'])
                block,tally=ft.examples(atlas,a,h[mode+'_view'],old[mode],w,radio)
                records.append(block)
                count.update(tally)
            seen.update(test)
            count.update(folds=1,walks=len(test))
        check(len(seen)==len(rows),'Uncovered walks')
        stats[site]=count
        print(mode,site,count['marks'],count['new'],flush=True)
    check(len(records)==311 and files==sv.rt.p.ready() and idx==held.ready()
          and cache==(sv.ready() if radio else sv.sv.ready()),'Changed inputs')
    return stats,records


def main(mode):
    check(mode in ('research','phone'),'Unknown training data')
    src=version()
    stats,records=samples(mode)
    total=sum(stats.values(),Counter())
    check(total['marks']==4032 and total['folds']==20 and total['walks']==311,'Missing training')
    outputs={}
    checks={}
    for key in ('plain','arc'):
        x,y,w=[np.concatenate(b) for b in zip(*(r[key] for r in records),strict=True)]
        check(x.shape==(total[key],137),'Wrong features '+str(x.shape))
        m=HistGradientBoostingRegressor(max_iter=96,max_leaf_nodes=11,learning_rate=.07,
                 l2_regularization=5.,min_samples_leaf=80,random_state=714403,early_stopping=False)
        m.fit(x,y,sample_weight=w/w.mean())
        outputs[key]=serialize(m,key)
        diff=float(abs(m.predict(x)-trees.predict(outputs[key],x)).max())
        check(diff<1.e-12,'Nonportable result')
        checks[key]=diff
    check(src==version(),'Sources changed')
    p=HERE/('weights-'+mode+'.json')
    with p.open('x',encoding='utf8',newline='\n') as f:
        json.dump(outputs,f,allow_nan=False,separators=(',',':'))
        f.write('\n')
    save('fit-'+mode,dict(source=src,mode=mode,sites=stats,total=total,
                        sklearn=__version__,max_abs=checks,weights=digest(p)))
    print(mode,total,checks,flush=True)


def load(key):
    r=read('fit-'+key)
    check(r['source']==version() and r['weights']==digest(HERE/('weights-'+key+'.json')),
          'Model changed')
    return read('weights-'+key)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
