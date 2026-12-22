"""Generate every trajectory before scoring using official marked positions."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from field16 import assessment
from map_motion import compute, diagnose, inputs, motion, policy as old, returning, surface, MODES
from uah_trial import compare
from . import build, learn, policy, rank, HERE, stamps
from .sensors import sv


def source(group):
    src=learn.version() | stamps('rank.py evaluate.py fit.json policy.py ../map_motion/returning.py '
        '../map_motion/fallback.py ../map_motion/preference.json ../map_motion/stride.json '
        '../map_motion/diagnose.py ../map_motion/compute.py ../route_transfer/online.py '
        '../field16/assessment.py ../uah_trial/compare.py ../outage/evaluate.py '
        '../paired/score.py ../tracking/evaluate.py ../map_motion/returning.json causes.json')
    if group=='regression':
        src.update(stamps('choice.json development.json'))
    return src


def prior(a,group,i,m,coef):
    maps,peaks=compute.results(group,'blended',i,m)
    display=returning.Bridge(coef)
    age=a[m+'_age']
    stream=zip(a[m],maps['grid'],age,peaks[1],a['power'],a['rise'],strict=True)
    base=np.array([display.tick(*row)[1] for row in stream])
    return base,age,peaks


def predict(args):
    group,i=args
    a=inputs.load(i)
    coef=np.array(old.read('preference')['coefficients'])
    data=build.load(build.path(i),group)
    net=learn.load(i)
    state=motion.Motion(surface.surface(a).angle,motion.coefficients(i))
    stream=zip(a['heading'],a['velocity'],a['turn'],a['rise'],strict=True)
    step=np.array([.5*sum(state.tick(*u)) for u in stream])
    f=a['floor']
    tracks=rank.banks(data,net,f,step)
    k=len(f)//2
    prefix=rank.banks({key:x[:k] for key,x in data.items()},net,f[:k],step[:k])
    for name,pair in prefix.items():
        for left,right in zip(pair,tracks[name],strict=True):
            np.testing.assert_array_equal(left,right[:k])
    runs={}
    for m in MODES:
        base,age,peaks=prior(a,group,i,m,coef)
        np.testing.assert_array_equal(base[:,2],f)
        views=rank.render(base,age,tracks)
        if m=='none':
            grid=peaks
            early=rank.render(base[:k],age[:k],prefix)
            for name,view in views.items():
                np.testing.assert_array_equal(early[name],view[:k])
        runs[m]=views,age
    print(group,i,len(f),flush=True)
    return a['t'],runs,tracks,grid,diagnose.baseline(i)


def retrieval(labels,runs):
    rows=[]
    for i,(_,_,t,origin,y) in labels.items():
        times,bundle,tracks,grid,mag=runs[i]
        np.testing.assert_array_equal(t,times)
        views=bundle['none'][0]
        f=views['prior'][:,2]
        k=t.searchsorted(y[1:,0],side='right')-1
        def hit(pair,minimum):
            return diagnose.candidates(t,origin,y,f,(pair[0].reshape(len(t),-1),
                                        pair[1].reshape(len(t),-1)),minimum).any(1)
        hits=hit(grid,.02)|hit(mag,0.)
        row={'old_candidates':hits}
        for name,view in views.items():
            row[name]=compare.success(compare.evaluate(t,view,y,origin))
        for name,pair in tracks.items():
            row[name+'_active']=pair[1][k]>.10
            row[name+'_near']=hit(pair,.10)
        rows.append(row)
    d={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    masks=dict(hit=d['prior'],empty=~d['prior']&~d['old_candidates'],
               available=~d['prior']&d['old_candidates'])
    return {name:dict(n=int(m.sum()),**{key:int((m&v).sum()) for key,v in d.items()})
            for name,m in masks.items()}


def main(group):
    if group not in ('development','regression'):
        raise ValueError('Partition')
    src=source(group)
    selection=None
    if group=='regression':
        selection=policy.selected()
        if source('development')!=policy.read('development')['source']:
            raise ValueError('Changed development')
    ids=compute.ids(group)
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs=dict(zip(ids,pool.map(predict,[(group,i) for i in ids]),strict=True))
    labels=assessment.labels(group)
    if tuple(labels)!=tuple(ids):
        raise ValueError('Partition order')
    tables={}
    for m in MODES:
        rows=[(label,*runs[i][1][m]) for i,label in labels.items()]
        tables[m]=table=assessment.table(rows)
        if group=='regression':
            control=old.read('returning')['modes'][m]
            if any(table[k]['prior']!=control[k]['smooth'] for k in ('scores','screens')):
                raise ValueError('Changed control')
        print(m,[(name,s['pass5'],s['pass3'],s['p90_m'],table['screens'][name]['reverse_1'])
                  for name,s in table['scores'].items()],flush=True)
    lookup=retrieval(labels,runs)
    if any(row['n']!=policy.read('causes')[group][k]['n'] for k,row in lookup.items()):
        raise ValueError('Different cases')
    if src!=source(group):
        raise ValueError('Changed inputs')
    sv.train.dump(HERE/(group+'.json'),dict(source=src,selected=selection,modes=tables,
                  candidates_without_wifi=lookup,logs=len(ids),prefix_checks=len(ids)))


if __name__=='__main__':
    main(sys.argv[1])
