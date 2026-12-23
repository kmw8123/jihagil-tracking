"""Apply frozen reliability models, then open development truth for scoring."""
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from passability import load
from . import evaluate as e,quality as q,train as t,stamp,read,save,check

PAIRS=(('graph','drawing'),('signal','drawing'),('drawing','cautious'))


def training(mode):
    return 'research' if mode=='external' else mode


def version(mode):
    key=training(mode)
    return e.version(mode)|t.version(key)|stamp('model-'+key+'.json calibrate.py results-'+mode+'.json')


def views(a,layers,models):
    features=q.features(a,layers)
    score={k:models[k].predict(v) for k,v in features.items()}
    shown={k:q.display(a,v) for k,v in score.items()}
    shown['cautious']=q.display(a,score['drawing'],True)
    return shown,score


def verified(a,layers,models):
    data=q.inputs(a)
    full,scores=views(data,layers,models)
    n=len(data['t'])//2
    head,p=views({k:v[:n] for k,v in data.items()},layers,models)
    for old,new in ((full,head),(scores,p)):
        for k,v in new.items():
            np.testing.assert_allclose(old[k][:n],v,rtol=0.,atol=1.e-7,equal_nan=True)
    return full,scores


def main(mode):
    src=version(mode)
    key=training(mode)
    models=t.models(key)
    files=e.p.ready(mode)
    ref=read('results-'+mode)
    check(ref['source']==e.version(mode),'Stale controls')
    grade=e.Grade(mode)
    scores={k:[] for k in models}
    target=[]
    for site in e.p.sites(mode):
        layers=load(site) if mode!='external' else {}
        for i in range(e.p.count(site)):
            a=e.p.load(mode,site,i,files)
            y,p=verified(a,layers,models)
            grade.add(site,i,a,y|dict(prior=a['base'],graph=a['graph'],raw_graph=a['raw_graph']))
            row=grade.records['raw_graph'][-1]
            ok=row[:,1]==1
            marks=e.ev.truth(site,i)[1:,0]
            ix=a['t'].searchsorted(marks,side='right')-1
            check(ix.min()>=0 and np.all(marks-a['t'][ix]<=.501),'Bad marker')
            target.append(np.c_[row[ok,0]<=3.,row[ok,0]<=5.].astype(float))
            for k,v in p.items():
                scores[k].append(v[ix[ok]])
        print(mode,site,grade.walks,flush=True)
    report=grade.result(PAIRS)
    valid=np.vstack(target)
    totals=read('model-'+key)['inputs']['drawing']['pooled']
    rate=np.array([totals[r]['correct']/totals[r]['n'] for r in ('3','5')])
    quality={k:t.grade(np.vstack(data),valid,np.broadcast_to(rate,valid.shape)) for k,data in scores.items()}
    check(all(report['values'][k]==ref['values'][k] for k in ('prior','graph','raw_graph'))
          and src==version(mode) and files==e.p.ready(mode),'Stale comparison')
    for k,r in report['values'].items():
        z=r['scores']
        print(mode,k,z['pass3'],z['pass5'],z['changes_joint'],z['p90_m'],
              report['stats'].get(k,{}).get('reverse'),flush=True)
    save('calibrated-'+mode,dict(source=src,calibration=quality,**report))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
