"""Train the magnetic matcher only on whole-walk out-of-fold survey queries."""
import sys
from collections import Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn import __version__
from threadpoolctl import threadpool_limits
from survey_mix import survey as sv
from survey_mix.fit import serialize
from future_risk import held,trees
from coast_choice.fit import grade,motion
from . import field,model as m,stamp,save,read,check,SITES


def version():
    return stamp('PLAN.md __init__.py fit.py field.py model.py ../future_risk/held.json '
        '../future_risk/held.py ../future_risk/trees.py ../survey_mix/survey.py ../survey_mix/survey.json '
        '../survey_mix/fit.py ../history_rank/survey.py ../history_rank/survey.json ../history_rank/estimator.py '
        '../signal_sequence/prepare.py ../sequence_match/samples.py ../coast_choice/model.py ../coast_choice/fit.py '
        '../route_transfer/online.py ../route_transfer/evaluate.py ../aihub71420/advantage_data.py '
        '../signal_match/features.py ../tracking/motion.py')


def collect(mode):
    radio=mode=='research'
    files=sv.rt.p.ready()
    cache=sv.ready() if radio else sv.sv.ready()
    idx=held.ready()
    stats,rows,blocks={},{},{}
    for site in SITES:
        train=sv.rt.p.train(site,files)
        encoded=[field.routes(w) for w in train]
        seen=set()
        stats[site]=tally=Counter()
        rows[site]=[]
        pieces=[]
        for fold,ref,query in sv.folds([w['mark'] for w in train]):
            check(set(ref).isdisjoint(query) and seen.isdisjoint(query) and
                  set(ref)|set(query)==set(range(len(train))),'Overlapping survey')
            atlas=field.Atlas([encoded[i] for i in ref])
            for j in query:
                i=int(j)
                w=train[i]
                h=sv.load(site,i,cache) if radio else sv.sv.load(site,i,cache['files'])
                if radio:
                    check(int(h['fold'].item())==fold,'Wrong session')
                old=held.load(site,i,idx)
                np.testing.assert_array_equal(old['t'],h['t'])
                for k in ('t','v'):
                    np.testing.assert_array_equal(h[k],w[k])
                a=dict(t=h['t'],s=h[mode+'_s'],v=h['v'],z=h[mode+'_z'],score=h[mode+'_q'])
                base=old[mode]
                data=m.inputs(atlas,a,h[mode+'_view'],base,w['mag'],w['valid'])
                y,z=w['mark'][1:],w['z'][1:]
                block,count=m.targets(data,a,base,y,z)
                tally.update(count)
                tally.update(walks=1,ticks=len(base),options=len(data['row']))
                pieces.append(block)
                rows[site].append(({k:a[k] for k in ('v','s','t')},base,data,y,z))
            seen.update(query)
            tally.update(folds=1)
        check(len(seen)==len(train),'Lost query')
        blocks[site]=tuple(np.concatenate(q) for q in zip(*pieces,strict=True))
        print(mode,site,dict(tally),flush=True)
    check(files==sv.rt.p.ready() and cache==(sv.ready() if radio else sv.sv.ready())
          and idx==held.ready(),'Changed training input')
    return stats,rows,blocks


def train(blocks,skip):
    xs=[b for k,b in blocks.items() if k!=skip]
    x,y,w=[np.concatenate(p) for p in zip(*xs,strict=True)]
    check(x.shape==(len(y),m.WIDTH) and len(w)==len(x) and np.isfinite(y).all(),'Labels')
    model=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=10,min_samples_leaf=75,
        learning_rate=.07,l2_regularization=5.,random_state=714253,early_stopping=False)
    model.fit(x,y,sample_weight=w/w.mean())
    return model


def calibrate(blocks,rows,mode):
    folds={}
    for site in SITES:
        model=train(blocks,site)
        sums={str(k):Counter() for k in m.CUTS}
        for a,base,data,y,z in rows.pop(site):
            choice=m.choose(data,model.predict)
            for cut in m.CUTS:
                screen,n=m.display(a,base,choice,cut)
                sums[str(cut)].update(grade(base,screen,a['t'],y,z))
                sums[str(cut)].update(active=n,reverse=motion(base,screen)['reverse'])
        folds[site]=sums
        print(mode,'validation',site,[q['pass5'] for q in sums.values()],flush=True)
    pooled={str(c):sum((row[str(c)] for row in folds.values()),Counter()) for c in m.CUTS}
    def key(c):
        t=pooled[str(c)]
        return (t['pass5'],-t['loss'],t['pass3'],-t['reverse'],c)
    return max(m.CUTS,key=key),folds,pooled


def main(mode):
    check(mode in ('research','phone'),'Training only')
    src=version()
    stats,rows,blocks=collect(mode)
    total=sum(stats.values(),Counter())
    check((total['walks'],total['marks'],total['eligible'],total['folds'])==(311,4032,3958,20),
          'Training coverage')
    best,folds,pooled=calibrate(blocks,rows,mode)
    held_stats=read('../future_risk/held')['total'][mode]
    check(all(pooled[str(m.HOLD)][k]==held_stats[k] for k in ('pass3','pass5','marks')),'Baseline')
    fit=train(blocks,None)
    bank=serialize(fit,'magnetic_path')
    err=max(float(abs(fit.predict(x)-trees.predict(bank,x)).max()) for x,_,_ in blocks.values())
    check(err<1.e-12 and src==version(),'Fit changed')
    save('weights-'+mode,dict(mode=mode,source=src,threshold=best,model=bank))
    save('fit-'+mode,dict(mode=mode,source=src|stamp('weights-'+mode+'.json'),sites=stats,total=total,
                         threshold=best,folds=folds,summary=pooled,max_abs=err,sklearn=__version__))
    print(mode,total,best,pooled,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
