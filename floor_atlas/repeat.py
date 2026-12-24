"""Control for the route-exclusion distribution shift using other recorded traversals."""
from collections import Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn import __version__
from future_risk import trees
from survey_mix.fit import serialize
from survey_mix.survey import folds
from threadpoolctl import threadpool_limits
from . import replay,gate,stamp,check,SITES,save,joint


def version():
    return replay.version()|stamp('joint.py repeat.py gate.py AGAIN.md ../survey_mix/fit.py '
        '../survey_mix/survey.py ../aihub71420/advantage_data.py ../future_risk/trees.py')


def examples(w,r):
    x,z,level=joint.measure(w,r)
    y=w['mark']
    j,ok=gate.at(w['t'],y)
    check(ok.all(),'Missing training sample')
    point,which,_=joint.expand(w,z,level,level)
    valid=(abs(point[j]-w['z'][1:])<=5)&(which[j]==y[1:,3])
    return x[j//2],valid


def collect():
    d=replay.s.ready()
    blocks={}
    placements={}
    for s in SITES:
        train=replay.s.load(s,'train',d)
        rows={}
        info=Counter()
        for _,ref,query in folds([w['mark'] for w in train]):
            atlas_rows=[train[j] for j in ref]
            check(not set(ref)&set(query),'Overlap')
            levels=np.unique(np.concatenate([w['mark'][:,3] for w in atlas_rows]))
            atlas=replay.g.Atlas(atlas_rows,levels)
            keys={replay.undirected(replay.seq(w['mark'])) for w in atlas_rows}
            for j in query:
                w=train[j]
                n=len(w['t'])
                r=replay.infer(w,atlas,n)
                if j==query[0]:
                    for k,v in replay.infer(w,atlas,n//2).items():
                        np.testing.assert_allclose(v,r[k][:len(v)],rtol=0.,atol=1.e-9)
                r['levels']=levels
                check(j not in rows,'Double query')
                a,b=examples(w,r)
                repeated=replay.undirected(replay.seq(w['mark'])) in keys
                info.update(total=len(b),hits=int(b.sum()),same=int(repeated)*len(b),
                   same_hit=int(repeated)*int(b.sum()),ticks=n,walks=1)
                rows[j]=(a,b)
            info.update(cuts=1)
            print(s,dict(info),flush=True)
        blocks[s]=tuple(np.concatenate(c) for c in zip(*(rows[j] for j in range(len(train))),strict=True))
        placements[s]=info
    return blocks,placements


def curve(y,p):
    return {str(c):Counter(used=int((p>=c).sum()),pass5=int(((p>=c)&y).sum())) for c in joint.CUTS}


def choose(a,b):
    for c in joint.CUTS[:-1]:
        if all(d[str(c)]['used']>=50 and d[str(c)]['pass5']>=.95*d[str(c)]['used'] for d in (a,b)):
            return c
    return 1.01


def main():
    src=version()
    survey,info=collect()
    held={s:[] for s in SITES}
    for s,i,w,r in replay.walks('train'):
        held[s].append(examples(w,r))
    route={s:tuple(np.concatenate(c) for c in zip(*d,strict=True)) for s,d in held.items()}
    def train(skip):
        x,y=[np.concatenate(a) for a in zip(*(b for data in (survey,route) for s,b in data.items() if s!=skip),strict=True)]
        model=HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=8,min_samples_leaf=55,
            l2_regularization=4.,learning_rate=.065,random_state=714332,early_stopping=False)
        return model.fit(x,y)
    rows={'repeat':[],'route':[]}
    for s in SITES:
        model=train(s)
        for k,table in [('repeat',survey),('route',route)]:
            x,y=table[s]
            rows[k].append((y,model.predict_proba(x)[:,1]))
    pooled={}
    for k,values in rows.items():
        y,p=map(np.concatenate,zip(*values,strict=True))
        check(len(y)==4032,'Missing points')
        pooled[k]=dict(marks=len(y),pass5=int(y.sum()),curve=curve(y,p))
    cut=choose(pooled['repeat']['curve'],pooled['route']['curve'])
    final=train(None)
    bank=serialize(final,'risk')
    err=max(float(abs(final.predict_proba(a)[:,1]-trees.predict(bank,a)).max())
            for data in (survey,route) for a,y in data.values())
    check(err<1.e-11 and version()==src,'Serialization')
    save('repeat',dict(source=src|stamp('train.json'),sites=info,total=sum(info.values(),Counter()),
             cut=cut,sklearn=__version__,model=bank,pooled=pooled,difference=err))
    print('balanced',cut,pooled,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
