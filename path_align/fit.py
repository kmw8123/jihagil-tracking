"""Calibrate the correction on held buildings of the training set only."""
from collections import Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn import __version__
from threadpoolctl import threadpool_limits
from future_risk import trees
from magnetic_path.fit import motion,grade,serialize
from . import cache,model as m,read,stamp,save,KINDS,SITES,check
sv=cache.tr.sv


def version():
    return stamp('COMPARISON.md model.py fit.py train-phone.json train-research.json '
                 '../radio_gate/receiver.py ../future_risk/held.json')|cache.version(
                 'phone',True)|cache.version('research',True)


def args(w,a,n):
    g=(n+1)//2
    return (*(w[k][:n] for k in ('t','v','base','p','info','pulse')),
            a['s'][:n],a['z'][:g],a['score'][:g])


def collect():
    stats={k:{} for k in KINDS}
    buckets={s:[] for s in SITES}
    records={s:[] for s in SITES}
    for mode in KINDS:
        radio=mode=='research'
        key=sv.ready() if radio else sv.sv.ready()['files']
        for s,i,w in cache.walks(mode,True):
            survey=sv.load(s,i,key) if radio else sv.sv.load(s,i,key)
            for f in ('t','v'):
                np.testing.assert_array_equal(w[f],survey[f])
            a=dict(s=survey[mode+'_s'],z=survey[mode+'_z'],score=survey[mode+'_q'])
            d=m.features(*args(w,a,len(w['t'])))
            samples,count=m.labels(d,w['t'],w['marks'],w['truth'])
            buckets[s].append(samples)
            records[s].append((mode,w,a))
            stats[mode].setdefault(s,Counter()).update(walks=1,marks=len(w['marks']),eligible=count,
                                                 samples=len(samples[1]),ticks=len(w['t']))
        totals=sum(stats[mode].values(),Counter())
        check((totals['walks'],totals['marks'],totals['eligible'])==(311,4032,3958),'Lost annotations')
        print(mode,dict(totals),flush=True)
    blocks={s:tuple(np.concatenate(x) for x in zip(*c,strict=True)) for s,c in buckets.items()}
    return stats,blocks,records


def train(blocks,skip=None):
    x,y,w=[np.concatenate(cols) for cols in zip(*(b for s,b in blocks.items() if s!=skip),strict=True)]
    check(len(y)>0 and x.shape==(len(y),m.WIDTH) and np.isfinite(y).all() and (w>0).all(),'Invalid labels')
    net=HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=12,learning_rate=.06,
             min_samples_leaf=90,l2_regularization=7.,random_state=714271,early_stopping=False)
    return net.fit(x,y,sample_weight=w/w.mean())


def select(summary):
    def key(c):
        scores=sum((Counter(summary[k][str(c)]) for k in KINDS),Counter())
        return scores['pass5'],-scores['loss'],scores['pass3'],-scores['reverse'],c
    return max(m.CUTS,key=key)


def calibrate(blocks,rows):
    folds={k:{} for k in KINDS}
    for s in SITES:
        net=train(blocks,s)
        for k in KINDS:
            folds[k][s]={str(c):Counter() for c in m.CUTS}
        for mode,w,a in rows.pop(s):
            d=m.features(*args(w,a,len(w['t'])))
            choice=m.choices(d,net.predict)['joint']
            for c in m.CUTS:
                path,enabled=m.display(d,w['v'],choice,c)
                stats=folds[mode][s][str(c)]
                stats.update(grade(d['base'],path,w['t'],w['marks'],w['truth']))
                stats.update(reverse=motion(d['base'],path)['reverse'],enabled=enabled)
        print(s,[[v['pass5'] for v in folds[k][s].values()] for k in KINDS],flush=True)
    summary={k:{str(c):sum((d[str(c)] for d in folds[k].values()),Counter())
                for c in m.CUTS} for k in KINDS}
    for mode in KINDS:
        base=read('../future_risk/held')['total'][mode]
        check(all(summary[mode][str(m.HOLD)][k]==base[k] for k in ('marks','pass3','pass5')),'Baseline')
    return select(summary),folds,summary


def main():
    src=version()
    sites,blocks,rows=collect()
    cut,folds,summary=calibrate(blocks,rows)
    net=train(blocks)
    bank=serialize(net,'path_align')
    err=max(float(abs(net.predict(x)-trees.predict(bank,x)).max()) for x,_,_ in blocks.values())
    check(err<1.e-12 and version()==src,'Unstable training')
    save('weights',dict(source=src,threshold=cut,model=bank))
    save('fit',dict(source=src|stamp('weights.json'),threshold=cut,sites=sites,folds=folds,
                    summary=summary,sklearn=__version__,max_abs=err))
    print(cut,err,[summary[k][str(cut)] for k in KINDS],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
