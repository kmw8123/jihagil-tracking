"""Train paired correction value on reference-disjoint survey folds only."""
from collections import Counter
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from anchor_memory.features import surrogate
from . import streams as st,features as feat
from .survey import Survey

b=st.b
MODEL=st.OUT/'shadow.joblib'
LEADS=(0,2,4,8)


def version():
    return st.code('MODEL.md','train.py','features.py','survey.py','streams.py',
        '../sequence_match/samples.py','../anchor_memory/features.py','../signal_sequence/early.py',
        '../corridor_bank/crossfit.py','../aihub71420/advantage_data.py')


def target(base,proposed):
    prior=base[:,None]<=5.
    predicted=proposed<=5.
    gain=predicted&~prior
    loss=~predicted&prior
    small=(proposed<=3.).astype(float)-(base[:,None]<=3.)
    return gain.astype(float)-1.5*loss+.2*small


def examples(s,off,w,atlas):
    y=w['mark'][1:]
    z=w['z'][1:]
    at=w['t'].searchsorted(y[:,0],side='right')-1
    if (at<0).any() or (y[:,0]-w['t'][at]>.501).any():
        raise ValueError('Invalid training clock')
    valid=np.isfinite(s).all(1)
    first=b.before(np.where(valid,s[:,2],np.nan))
    same=valid[at]&(s[at,2]==y[:,3])
    j,l=np.nonzero((at[:,None]-LEADS>=first[at,None])&same[:,None])
    ticks=at[j]-np.array(LEADS)[l]
    u=w['v'].cumsum()
    base=feat.xy(s)
    stats=Counter(markers=len(at),same_floor=int(same.sum()),pass5=int((same&(abs(base[at]-z)<=5.)).sum()))
    if not len(j):
        return None,stats
    a=feat.candidates(s,off,w['v'],ticks,atlas)
    valid=a['ok']
    # Future movement is allowed only on the label side of the training objective.
    contrast=base[ticks]+u[at[j]]-u[ticks]-z[j]
    err=abs(contrast[:,None]+a['delta'])
    value=target(abs(contrast),err)
    weight=(1./(1.+.15*np.array(LEADS)[l]))/valid.sum(1).clip(1)
    wgt=np.broadcast_to(weight[:,None],err.shape)
    active=feat.mask(a,'motion')
    stats.update(rows=int(valid.sum()),gain=int((value[valid]>=.8).sum()),
                 loss=int((value[valid]<-1.).sum()))
    return ({k:x[valid] for k,x in a['data'].items()},value[valid],wgt[valid],active[valid]),stats


def rows():
    cache=b.c.ready()
    controls=b.p.c.load('control')['files']
    files=b.p.ready()
    parts=[]
    stats={}
    for year in b.p.YEARS:
        train=b.p.train(year,files)
        markers=[r['mark'] for r in train]
        for mode,split in (('route',b.c.train.split_indices),('session',b.c.train.sessions)):
            seen=set()
            for _,ref,query in split(markers):
                if set(ref)&set(query) or seen&set(query) or len(ref)+len(query)!=len(train):
                    raise ValueError('Training overlap')
                seen.update(query)
                atlas=Survey([train[i] for i in ref])
                for i in query:
                    job=year,'train',int(i)
                    w=train[i]
                    raw=b.p.c.inputs(job,controls)
                    np.testing.assert_array_equal(w['v'],raw['v'])
                    np.testing.assert_array_equal(w['t'],raw['t'])
                    views={'raw':raw['on']}
                    match=b.c.load(job,mode,cache)
                    views['aligned']=surrogate(views['raw'],w['v'],match)
                    for tag,s in views.items():
                        part,count=examples(s,raw['off'],w,atlas)
                        stats.setdefault(mode+'_'+tag,Counter()).update(count,walks=1)
                        if part is None:
                            continue
                        blocks,y,a,keep=part
                        # Favor a more accurate proxy. It approaches the quality of
                        # the development control, without using the development data.
                        parts.append((blocks,y,a*(3. if tag=='aligned' and mode=='session' else 1.),keep))
            if seen!=set(range(len(train))):
                raise ValueError('Training fold skipped a walk')
        print(year,'training complete',len(train),flush=True)
    blocks,ys,weights,masks=zip(*parts,strict=True)
    data={k:np.concatenate([a[k] for a in blocks]) for k in feat.CORE}
    return data,np.concatenate(ys),np.concatenate(weights),np.concatenate(masks),stats


def main():
    src=version()
    data,y,w,motion,stats=rows()
    if any(c['markers']!=4032 or c['walks']!=311 for c in stats.values()):
        raise ValueError('Unexpected training set')
    print('paired',len(y),stats,flush=True)
    models={}
    info={}
    for key in feat.COLUMNS:
        use=motion if key=='motion' else np.ones(len(y),bool)
        x=feat.flatten(data,key)[use]
        info[key]=dict(pairs=len(x),columns=x.shape[1])
        print(key,info[key],flush=True)
        models[key]=HistGradientBoostingRegressor(learning_rate=.08,max_iter=90,
            max_leaf_nodes=18,min_samples_leaf=60,l2_regularization=3.,
            early_stopping=False,random_state=714317).fit(x,y[use],sample_weight=w[use]/w[use].mean())
        del x
    if version()!=src:
        raise ValueError('Code changed during training')
    st.OUT.mkdir(exist_ok=True,parents=True)
    joblib.dump(models,MODEL)
    st.dump(st.HERE/'training.json',dict(source=src,weights=st.digest(MODEL),counts=stats,models=info))
    print('Models ready')


def ready():
    report=st.jsonfile(st.HERE/'training.json')
    if version()!=report['source'] or st.digest(MODEL)!=report['weights']:
        raise ValueError('Training version mismatch')
    return report,joblib.load(MODEL)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
