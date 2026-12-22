"""Score paired positions on the existing UAH checkpoints. No interpolated labels."""
import sys
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
from field16 import assessment
from map_motion import diagnose, compute as previous
from vector_match import evaluate as vector_eval
from uah_trial import compare
from tracking.train import xy
from . import compute, combine, decision, preference, prepare, HERE, MODES, read, stamps
from .prepare import sv

KINDS=('angle','old','flat')


def source(group):
    return preference.source() | stamps('evaluate.py preference.json ../map_motion/diagnose.py '
       '../vector_match/causes.json ../paired/score.py ../outage/evaluate.py '
       '../tracking/evaluate.py ../uah_trial/compare.py'+
       (' development.json choice.json' if group=='regression' else ''))


def predict(args):
    i,group=args
    a,b=prepare.load(i)
    coef=preference.load(i)
    series={}
    for kind in KINDS:
        series[kind]={}
        for m in MODES:
            base=b[m]
            age=a[m+'_age']
            peaks=compute.load(group,i,m,kind)
            features=combine.features(base,age,peaks,a,b['w'])
            views=combine.render(base,peaks,features,coef)
            series[kind][m]=views,age,peaks
    # Store only candidate inputs to re-identify the old failure groups retrospectively.
    prev=diagnose.baseline(i)
    _,grid=previous.results(group,'blended',i,'none')
    base,_,_=vector_eval.prior(
            a,group,i,'none',np.array(read('../map_motion/preference')['coefficients']))
    return a['t'],series,prev,grid,base,b['step']


def rows(labels,runs,kind,mode):
    return [(lbl,*runs[i][1][kind][mode][:2]) for i,lbl in labels.items()]


def recovery(labels,runs,kind,mode):
    parts=[]
    for i,(_,_,t,origin,y) in labels.items():
        times,all_runs,old,grid,base,_=runs[i]
        np.testing.assert_array_equal(t,times)
        views,age,(z,w,_)=all_runs[kind][mode]
        def hits(pred):
            return compare.success(compare.evaluate(t,pred,y,origin))
        def found(pair,limit=0.):
            return diagnose.candidates(t,origin,y,base[:,2],pair,limit)
        close=found(old).any(1)|found(grid,.02).any(1)
        test=found((z,w),.02)
        parts.append(np.column_stack([hits(base),close,np.diff(y[:,3])!=0,test.any(1),test[:,0],
                     *[hits(views[key]) for key in decision.NAMES]]))
    a=np.vstack(parts)
    before,exists,change,near,top=a.T[:5]
    masks=dict(hit=before,empty=~before&~exists,available=~before&exists,
               empty_change=~before&~exists&change,all=before|~before)
    out={}
    for name,mask in masks.items():
        d=dict(n=int(mask.sum()),near=int(near[mask].sum()),first=int(top[mask].sum()))
        for j,key in enumerate(decision.NAMES):
            d[key]=int(a[mask,j+5].sum())
        out[name]=d
    return out


def chords(labels,runs):
    arrays=defaultdict(list)
    for i,(_,_,t,origin,y) in labels.items():
        k=t.searchsorted(y[:,0],side='right')
        e,n=xy(y,origin).T
        start=e+1j*n
        vertical=np.cumsum(np.r_[0,np.diff(y[:,3])!=0])
        for width in (1,3,6):
            true=start[width:]-start[:-width]
            ok=(vertical[width:]==vertical[:-width])&(abs(true)>5.)&(y[width:,0]-y[:-width,0]>4.)
            for name,step in [('prior',runs[i][5]),('angle',runs[i][1]['angle']['none'][2][2])]:
                s=np.r_[0.,step.cumsum()][k]
                delta=s[width:]-s[:-width]
                error=abs(delta-true)
                yaw=abs(np.angle(delta*true.conj(),deg=True))
                arrays[str(width),name].append(np.c_[error[ok],yaw[ok],abs(delta[ok])])
    result=defaultdict(dict)
    for (width,name),pairs in arrays.items():
        d,yaw,length=np.vstack(pairs).T
        valid=length>1.e-6
        result[width][name]=dict(n=len(d),directions=int(valid.sum()),
            pass3=int((d<=3).sum()),pass5=int((d<=5).sum()),median_m=round(float(np.median(d)),4),
            p90_m=round(float(np.percentile(d,90)),4),yaw_deg=round(float(np.median(yaw[valid])),4))
    return dict(result)


def main(group):
    src=source(group)
    if group=='regression':
        decision.selected()
        if read('development')['source']!=source('development'):
            raise ValueError('Changed methods')
    ids=compute.ids(group)
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs=dict(zip(ids,pool.map(predict,[(i,group) for i in ids]),strict=True))
    labels=assessment.labels(group)
    ref=read('../vector_match/bounded-'+group)['modes']
    methods={}
    for kind in KINDS:
        score={}
        for m in MODES:
            table=score[m]=assessment.table(rows(labels,runs,kind,m))
            if any(table[k]['prior']!=ref[m][k]['medium'] for k in ('scores','screens')):
                raise ValueError('Existing control differs')
            if kind=='angle' or m in decision.PRIMARY:
                print(kind,m,[(name,s['pass5'],s['pass3'],s['p90_m'],table['screens'][name]['reverse_4'])
                               for name,s in table['scores'].items()],flush=True)
        methods[kind]=dict(modes=score,without_wifi=recovery(labels,runs,kind,'none'))
    if src!=source(group):
        raise ValueError('Changed experiment')
    report=chords(labels,runs)
    print(report,flush=True)
    sv.train.dump(HERE/(group+'.json'),dict(source=src,methods=methods,chords=report))


if __name__=='__main__':
    main(sys.argv[1])
