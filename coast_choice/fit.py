"""Leave-one-building-out replay on training walks only to choose a trust threshold."""
from collections import Counter
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn import __version__
from threadpoolctl import threadpool_limits
from survey_mix import survey as sv
from survey_mix.fit import serialize
from future_risk import held,trees
from route_transfer.evaluate import motion
from . import model as m,stamp,read,save,check,SITES


def version():
    return stamp('PLAN.md __init__.py fit.py model.py ../future_risk/held.json ../future_risk/held.py '
                 '../survey_mix/survey.json ../survey_mix/survey.py ../survey_mix/fit.py '
                 '../history_rank/survey.py ../history_rank/survey.json ../route_transfer/evaluate.py '
                 '../route_transfer/online.py ../history_rank/estimator.py ../future_risk/trees.py')


def collect(mode):
    previous=held.ready()
    radio=mode=='research'
    cache=sv.ready() if radio else sv.sv.ready()
    files=sv.rt.p.ready()
    groups={}
    raw={}
    stats={}
    for site in SITES:
        stats[site]=Counter()
        rows=[]
        raw[site]=[]
        for i,w in enumerate(sv.rt.p.train(site,files)):
            h=sv.load(site,i,cache) if radio else sv.sv.load(site,i,cache['files'])
            final=held.load(site,i,previous)
            np.testing.assert_array_equal(w['t'],final['t'])
            for k in ('t','v'):
                np.testing.assert_array_equal(h[k],w[k])
            a=dict(s=h[mode+'_s'],v=h['v'],t=h['t'],z=h[mode+'_z'],score=h[mode+'_q'])
            view,old=h[mode+'_view'],final[mode]
            y=w['mark'][1:]
            z=w['z'][1:]
            block,tally=m.examples(a,view,old,y,z)
            stats[site].update(tally)
            rows.append(block)
            raw[site].append((a,view,old,y,z))
        groups[site]=tuple(np.concatenate(x) for x in zip(*rows,strict=True))
        print(mode,'samples',site,len(raw[site]),stats[site]['pairs'],flush=True)
    check(files==sv.rt.p.ready() and previous==held.ready() and
          cache==(sv.ready() if radio else sv.sv.ready()),'Training changed')
    return groups,raw,stats


def train(groups,skip):
    parts=[g for s,g in groups.items() if s!=skip]
    check(len(parts)==(5 if skip is None else 4),'Bad split')
    x,y,w=[np.concatenate(t) for t in zip(*parts,strict=True)]
    reg=HistGradientBoostingRegressor(random_state=714240,max_iter=80,max_leaf_nodes=10,
                  learning_rate=.065,min_samples_leaf=70,l2_regularization=5.,early_stopping=False)
    reg.fit(x,y,sample_weight=w/w.mean())
    return reg


def grade(old,screen,t,y,z):
    k=t.searchsorted(y[:,0],side='right')-1
    same=old[k,2]==y[:,3]
    before=abs(m.coord(old)[k]-z)
    after=abs(m.coord(screen)[k]-z)
    return Counter(marks=len(k),walks=1,pass3=int((same&(after<=3.)).sum()),
                   pass5=int((same&(after<=5.)).sum()),gain=int((same&(before>5.)&(after<=5.)).sum()),
                   loss=int((same&(before<=5.)&(after>5.)).sum()))


def calibrate(groups,raw,mode):
    sites={}
    for site in SITES:
        model=train(groups,site)
        counts={str(c):Counter() for c in m.CUTS}
        for a,view,old,y,z in raw[site]:
            outputs=m.rank(a,view,old,model.predict)
            for cut in m.CUTS:
                path,active=m.display(a,old,outputs,cut)
                tally=counts[str(cut)]
                tally.update(grade(old,path,a['t'],y,z))
                tally.update(active=active,reverse=motion(old,path)['reverse'])
        sites[site]=counts
        print(mode,'validation',site,[(k,r['pass5']) for k,r in counts.items()],flush=True)
    joint={str(c):sum((r[str(c)] for r in sites.values()),Counter()) for c in m.CUTS}
    def score(cut):
        r=joint[str(cut)]
        return r['pass5'],-r['loss'],r['pass3'],-r['reverse'],cut
    best=max(m.CUTS,key=score)
    return best,sites,joint


def main(mode):
    check(mode in ('research','phone'),'Training input')
    src=version()
    groups,raw,stats=collect(mode)
    total=sum(stats.values(),Counter())
    check(total['marks']==4032 and total['eligible']==3958 and sum(map(len,raw.values()))==311,
          'Incomplete training')
    best,folds,summary=calibrate(groups,raw,mode)
    ref=read('../future_risk/held')['total'][mode]
    check(all(summary[str(m.HOLD)][k]==ref[k] for k in ('pass3','pass5','marks')),'Held baseline')
    reg=train(groups,None)
    bank=serialize(reg,'coast')
    err=max(float(abs(reg.predict(x)-trees.predict(bank,x)).max()) for x,_,_ in groups.values())
    check(src==version() and err<1.e-12,'Training mismatch')
    save('weights-'+mode,dict(source=src,model=bank,threshold=best,mode=mode))
    save('fit-'+mode,dict(source=src|stamp('weights-'+mode+'.json'),sites=stats,total=total,mode=mode,
                            threshold=best,folds=folds,summary=summary,max_abs=err,sklearn=__version__))
    print(mode,total,best,summary,flush=True)


def load(mode):
    w=read('weights-'+mode)
    check(w['mode']==mode and w['source']==version() and w['threshold'] in m.CUTS,'Stale estimator')
    return (lambda x:trees.predict(w['model'],x)),w['threshold']


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
