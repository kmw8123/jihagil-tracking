"""Train a single corrective gate on both views of the same training walks."""
from collections import Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn import __version__
from threadpoolctl import threadpool_limits
from future_risk import trees
from magnetic_path.fit import motion,grade,serialize
from . import training as tr,model as m,read,stamp,save,KINDS,SITES,check


def version():
    return stamp('fit.py model.py receiver.py train-phone.json train-research.json')|tr.version(
        'phone')|tr.version('research')


def collect():
    pieces={s:[] for s in SITES}
    rows={s:[] for s in SITES}
    sites={}
    for mode in KINDS:
        sites[mode]={}
        index=tr.ready(mode)
        for s in SITES:
            tally=Counter()
            for w in tr.streams(mode,s,index):
                d=m.design(*(w[k] for k in ('t','v','base','target','score','pulse')))
                np.testing.assert_array_equal(d['screen'],w['screen'])
                x,y,stats=m.examples(d,w)
                pieces[s].append((x,y))
                tally.update(stats)
                tally.update(walks=1)
                rows[s].append((mode,d,w['t'],w['marks'],w['truth']))
            sites[mode][s]=dict(tally)
        check(tr.ready(mode)==index,'Changed training walk')
        n=sum(map(Counter,sites[mode].values()),Counter())
        check((n['walks'],n['marks'],n['eligible'])==(311,4032,3958),'Training coverage')
        print(mode,dict(n),flush=True)
    blocks={s:tuple(np.concatenate(v) for v in zip(*p,strict=True)) for s,p in pieces.items()}
    return sites,blocks,rows


def train(blocks,skip=None):
    x,y=[np.concatenate(c) for c in zip(*(b for s,b in blocks.items() if s!=skip),strict=True)]
    check(x.shape==(len(y),m.WIDTH) and np.isfinite(y).all(),'Training input')
    net=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=10,learning_rate=.065,
             min_samples_leaf=50,l2_regularization=5.,random_state=714269,early_stopping=False)
    return net.fit(x,y)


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
        for mode,d,t,y,z in rows.pop(s):
            gain=net.predict(d['x'])
            for c in m.CUTS:
                weight=m.accept(d,gain,c)
                path=m.blend(d,weight) if c!=m.HOLD else d['base']
                stats=folds[mode][s][str(c)]
                stats.update(grade(d['base'],path,t,y,z))
                stats.update(reverse=motion(d['base'],path)['reverse'],enabled=int((weight>0).sum()))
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
    bank=serialize(net,'radio_gate')
    err=max(float(abs(net.predict(x)-trees.predict(bank,x)).max()) for x,_ in blocks.values())
    check(err<1.e-12 and version()==src,'Unstable training')
    save('weights',dict(source=src,threshold=cut,model=bank))
    save('fit',dict(source=src|stamp('weights.json'),threshold=cut,sites=sites,folds=folds,
                    summary=summary,sklearn=__version__,max_abs=err))
    print(cut,err,[summary[k][str(cut)] for k in KINDS],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
