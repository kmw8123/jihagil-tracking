"""Branch the last development display at confirmed, map-supported arrivals."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from correction_value import adaptive
from field_turn import evaluate as old
from . import winding,predict
from .geometry import fit_map,lookup,render
from .storage import (SITE,HERE,OUT,inputs,hashfile,train_fixes,version,features,
                      pm,verified,base,get,MODES,save,read)

NAMES=('direct','level','position','joint','carry','with_pressure')


def signature():
    return dict(version('geometry','replay'),wind=winding.signature(),
                direct=predict.signature(),control=adaptive.signature(),
                prior=hashfile(HERE.parent/'correction_value'/'metrics.json'))


def survey(sig):
    marks=list(train_fixes(SITE))
    turns=[]
    origin=None
    for i,y in enumerate(marks):
        job=SITE,'train',i
        d=get(job,sig['records'])
        if origin is None:
            origin=d['origin']
        np.testing.assert_array_equal(d['origin'],origin)
        t=d['t']
        turns.append(winding.signs(t,y,features(job,t)[1])[0])
    bank=fit_map(marks,origin,turns)
    if len(bank)!=13 or sum(r.support for r in bank)!=192:
        raise ValueError('Incomplete survey')
    return bank,origin


def mapped(bank,s,signal,by_turn):
    out={}
    for t in np.flatnonzero(signal):
        a=lookup(bank,s,t,signal[t],by_turn)
        if a is not None:
            out[t]=a
    return out


def apply(w,s,bank,direct,wind,pressure):
    prior=mapped(bank,s,direct,False)
    proposed=mapped(bank,s,wind,True)
    views=dict(baseline=s)
    for key,links,mode in [('direct',prior,'joint'),('level',proposed,'floor'),
                           ('position',proposed,'position'),('joint',proposed,'joint'),
                           ('carry',proposed,'dead_reckon'),('with_pressure',proposed,'joint')]:
        views[key]=s if pressure and key!='with_pressure' else render(s,w['active'],links,mode)[0]
    return views,prior,proposed


def path(job,mode):
    if job not in pm.jobs() or mode not in MODES:
        raise ValueError('Only development walks')
    return OUT/f'replay-{job[0]}-{job[2]}-{mode}.npz'


def baseline(job,mode,sig,preds):
    w=base(job,mode,sig)
    p=verified(adaptive.predict.path(job,mode),preds)
    ref=verified(old.path(job,mode),sig['views'])
    s=adaptive.replay(w,p,ref)[0]['persistent']
    return w,s


def main():
    src=signature()
    sig=inputs()
    preds=adaptive.predict.predictions()
    direct=predict.predictions()
    turn=read('wind_pred')
    if turn['weights']!=read('winding')['weights'] or turn['source']!=winding.signature():
        raise ValueError('Winding model changed')
    bank,origin=survey(sig)
    log=dict(source=src,events=direct['weights'],wind=turn['weights'],control=preds['weights'],
             survey=dict(links=len(bank),observations=sum(r.support for r in bank),
                opposite=sum(r.winding*np.sign(r.dest-r.origin)<0 for r in bank).item()),
             checks=0,files={},frames=0)
    for j,job in enumerate(pm.jobs()):
        if job[0]==SITE:
            a=verified(predict.path(job),direct['files'])['signal']
            b=verified(winding.path(job),turn['files'])['signal']
            d=get(job,sig['records'])
            np.testing.assert_array_equal(d['origin'],origin)
        for mode in MODES:
            w,s=baseline(job,mode,sig,preds['files'])
            if job[0]==SITE:
                aux=pm.load(pm.cache(job,'full' if mode=='fast' else mode))
                pressure=bool(aux['pressure'])
                views,p,q=apply(w,s,bank,a,b,pressure)
                if mode=='fast':
                    stop=len(s)//2
                    prefix=apply(dict(active=w['active'][:stop]),s[:stop],bank,a[:stop],b[:stop],pressure)[0]
                    for key in views:
                        np.testing.assert_array_equal(prefix[key],views[key][:stop])
                    log['checks']+=1
                for key,links in [('directlink',p),('turnlink',q)]:
                    h=np.zeros(len(s),int)
                    for t,link in links.items():
                        h[t]=int(np.sign(link.dest-link.origin))
                    views[key]=h
                views['pressure']=np.array(pressure)
            else:
                views=dict(baseline=s)
            f=path(job,mode)
            np.savez(f,**views)
            log['files'][f.name]=hashfile(f)
            log['frames']+=len(s)
        if j%20==19:
            print('replayed',j+1,flush=True)
    if (log['checks']!=24 or len(log['files'])!=252 or log['frames']!=226132 or
            signature()!=src):
        raise ValueError('Incomplete display comparison')
    save('replay',log)
    print(log['survey'],log['checks'],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
