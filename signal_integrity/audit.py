"""Diagnostic classifiers never modify the positioning output."""
import json
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from .measure import BLOCKS, HERE, SIZES, read, gather


def groups(d):
    pair=d['gap']>=12.
    same=d['same']
    running=(d['speed']>=.75).all(1)
    both=d['wifi_2s'].all(1)
    matched=same&running&d['internal']&(np.abs(d['speed'][:,0]-d['speed'][:,1])<=.10)
    return dict(pairs=pair, long=pair&(d['gap']>=24.), same=pair&same,
                moving=pair&same&running, change=pair&~same, both=pair&both,
                internal=pair&d['internal'], speed_matched=pair&matched)


def count(b):
    return int(np.sum(b))


def pack(q):
    return np.asarray(q,float).round(5).tolist()


def paired_interval(d, mask, scores):
    # Resample entire reverse-grouped route clusters; duplicate sessions stay together.
    _, groups=np.unique(d['route'][mask],return_inverse=True)
    num=np.bincount(groups,weights=np.asarray(scores,float)[mask])
    den=np.bincount(groups)
    n=len(num)
    if not n:return None
    sampled=np.random.default_rng(1222).integers(0,n,(3000,n))
    res=num[sampled].sum(1)/den[sampled].sum(1)
    return pack([num.sum()/den.sum(), *np.percentile(res,[2.5,97.5])])


def status(d, mask):
    c=np.bincount(d['status'][mask],minlength=4)
    return dict(n=int(c.sum()),ok=int(c[0]),xy=int(c[1]),floor=int(c[2]),both=int(c[3]))


def summary(d, mask, train, full=True):
    info=dict(n=count(mask),routes=len(np.unique(d['route'][mask])))
    if not mask.any():return info
    indicators=['wifi_callback','wifi_2s','wifi_n','ble_n','acc_std','gyro_mean','speed',
                'map_ready','posterior','class_jump','class_switch']
    if train:
        indicators+=['weak_target']
        info['used']=count(mask&d['valid'])
    else:
        indicators+=['display_speed','display_difference','display_difference_2m','display_switch']
        info['score']=status(d,mask)
    for k in indicators:
        info[k]=pack(d[k][mask].mean(0))
    for k,b in [('wifi_peak',d['wifi_2s'].all(1)),
                ('map_similarity',d['map_ready'].all(1))]:
        info[k]=dict(pairs=count(mask&b),mean=pack(d[k][mask&b].mean(0)) if (mask&b).any() else None)
    if full:
        cols=['wifi_2s','wifi_peak','speed','posterior','class_jump','map_similarity']
        if not train:cols+=['display_difference','display_difference_2m']
        info['end_minus_middle']={}
        for k in cols:
            m=mask.copy()
            if k=='wifi_peak':m &= d['wifi_2s'].all(1)
            if k=='map_similarity':m &= d['map_ready'].all(1)
            info['end_minus_middle'][k]=paired_interval(d,m,d[k][:,1]-d[k][:,0])
    return info


def describe(batch, train):
    d,meta=batch
    g=groups(d)
    out=dict(**meta,marks=len(d['gap']),counts={},groups={},by_year={})
    for name,mask in g.items():
        out['groups'][name]=summary(d,mask,train)
    for yr in SIZES:
        out['by_year'][yr]=summary(d,(d['year']==yr)&g['pairs'],train,False)
    if train:
        out['selected']=count(d['valid'])
        out['selected_pairs']=summary(d,g['pairs']&d['valid'],True,False)
        ref=read('signal_path/examples.json')
        for yr in SIZES:
            n=np.bincount(d['fold'][d['valid']&(d['year']==yr)],minlength=4)
            if n.tolist()!=ref[yr]['folds']:
                raise ValueError('Training example mismatch')
        out['by_fold']=[summary(d,g['pairs']&(d['fold']==s),True,False) for s in range(4)]
    else:
        a=out['counts']
        a['all']=status(d,d['gap']>0)
        ref=read('signal_path/diagnostic.json')['all']['all']
        if [a['all'][k] for k in ('n','ok','xy','floor','both')] != [
                ref[k] for k in ('n','pass5','only_xy','only_floor','both')]:
            raise ValueError('Incorrect display score')
        divergent=d['display_difference_2m'][:,1]>0
        low=d['posterior'][:,1]<.1
        for k,z in [('under12',d['gap']<12),('over60',d['gap']>60),('moving',d['speed'][:,1]>=.75),
                    ('slow',d['speed'][:,1]<.75),('wifi',d['wifi_2s'][:,1]>0),('silent',d['wifi_2s'][:,1]==0),
                    ('no_map',d['map_ready'][:,1]==0),('has_map',d['map_ready'][:,1]>0),
                    ('uncertain',d['posterior'][:,1]<.1),('high',d['posterior'][:,1]>=.1),
                    ('divergent',divergent),('div_low',divergent&low),('div_high',divergent&~low),
                    ('steady_low',~divergent&low),('steady_high',~divergent&~low),
                    ('same',d['same']),('change',~d['same'])]:
            a[k]=status(d,z)
            if k not in ('same','change'):a[k+'_same']=status(d,z&d['same'])
    return out


def wins(x):
    return (x[:,1]>x[:,0]).astype(float)+.5*(x[:,1]==x[:,0])


def classify(train, val):
    rows={}
    use=groups(train)['pairs']
    masks=groups(val)
    for block,names in BLOCKS.items():
        x, y = (np.stack([q[k] for k in names],axis=2) for q in (train,val))
        model=ExtraTreesClassifier(n_estimators=96,min_samples_leaf=20,random_state=1222,n_jobs=1)
        model.fit(x[use].reshape(-1,len(names)),np.tile([0,1],count(use)))
        posterior=model.predict_proba(y.reshape(-1,len(names)))[:,1].reshape(-1,2)
        score=wins(posterior)
        rows[block]={name:paired_interval(val,m,score) for name,m in masks.items()}
        rows[block]['years']={yr:round(float(score[masks['pairs']&(val['year']==yr)].mean()),5)
                              for yr in SIZES if (masks['pairs']&(val['year']==yr)).any()}
    return rows


def run(train, val):
    out=dict(train=describe(train,True),validation=describe(val,False),
             distinguish=classify(train[0],val[0]))
    raw=json.dumps(out,indent=2,allow_nan=False)+'\n'
    path=HERE/'audit.json'
    if path.exists() and json.loads(path.read_text('utf8'))!=out:
        raise ValueError('Unexpected drift')
    if not path.exists():path.write_text(raw,encoding='utf8',newline='\n')
    print(out['train']['marks'],out['validation']['counts']['all'])
    print(out['validation']['groups']['pairs'])
    print({k:a['pairs'] for k,a in out['distinguish'].items()})


if __name__=='__main__':
    run(gather('train'),gather('validation'))
