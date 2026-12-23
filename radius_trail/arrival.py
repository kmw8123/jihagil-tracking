"""Independent of labels until all six screen variants have been emitted for a walk."""
from collections import Counter,defaultdict
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer.online import cap
from . import landing as l,display,train,evaluate as evl,cache,read,save,check,source,digest,SITES

ev=evl.ev


def provenance():
    return l.provenance()|evl.provenance('phone')|source(
        'arrival.py landing-fit.json results-phone.json ../route_transfer/online.py')


def adjust(base,d,levels):
    check(len(base)==len(levels) and np.array_equal(d['level'],base[:,2]),'Wrong reference screen')
    out=base.copy()
    point=None
    for i,(x,y,floor) in enumerate(base):
        here=complex(x,y)
        aim=here
        if levels[i]!=floor:
            # Ignore weak or distant alternatives. Never teleport to another corridor.
            if d['confidence'][i]>.12 and d['near'][i]<=14. and abs(d['pos'][i]-here)<=18.:
                aim+=.65*cap(d['pos'][i]-here,10.)
        point=here if point is None else point+cap(aim-point,1.5)
        out[i]=point.real,point.imag,levels[i]
    return out


def forecast(o,w,a,atlas,edges,model,policy):
    level=l.prior(o,a['base'][0,2])
    np.testing.assert_array_equal(level,a['base'][:,2])
    d=l.inputs(o,w,a['v'],level,atlas,edges)
    prob=model.predict_proba(d['x'])[:,1]
    new=l.decode(d,prob,policy)
    check(new[0]==level[0] and (abs(new-level)<=1).all(),'Bad correction')
    return d,new,prob


def views(a,models,engine,site,i,files):
    inputs={k:a[k] for k in ('base','v','t','z','q')}
    original=display.rerank(inputs,models)[0]
    enabled=False
    n=len(a['t'])//2
    data=None
    if site==l.SITE:
        o,enabled,_=l.imu('validation',i)
        if enabled:
            raw=l.learn.p.load((site,'validation',i),files)
            check(not {'mark','z','POSI'}&set(raw),'Unexpected validation label')
            w={k:raw[k] for k in ('t','mag','valid')}
            data,new,p=forecast(o,w,inputs,*engine)
            cut=lambda s:{k:v[:n] for k,v in s.items()}
            part,small,q=forecast(cut(o),cut(w),cut(inputs),*engine)
            np.testing.assert_array_equal(new[:n],small)
            np.testing.assert_allclose(p[:n],q,atol=1.e-6,rtol=0.)
    result={}
    for name in ('prior','support'):
        b=original[name]
        floor=b.copy()
        if enabled:
            floor[:,2]=new
            joint=adjust(b,data,new)
            np.testing.assert_allclose(joint[:n],adjust(b[:n],part,small),atol=1.e-7,rtol=0.)
        else:
            joint=b.copy()
        for s in (b,floor,joint):
            ev.motion(floor,s) if s is not b else ev.motion(b,b)
        result[name]=b
        result[name+'_level']=floor
        result[name+'_joint']=joint
    return result,enabled


def subset(x,base,mask):
    a,b=x[mask],base[mask]
    hit,old=ev.success(a),ev.success(b)
    f,g=a[:,1].astype(bool),b[:,1].astype(bool)
    return dict(n=len(a),floor=int(f.sum()),pass5=int(hit.sum()),pass3=int(ev.success(a,3.).sum()),
                floor_gain=int((f&~g).sum()),floor_loss=int((g&~f).sum()),
                gain=int((hit&~old).sum()),loss=int((old&~hit).sum()),
                wrong_both=int((~f&(a[:,0]>5.)).sum()))


def main():
    lock=read('landing-fit')
    check(lock['source']==l.provenance() and lock['weights']==digest(l.WEIGHTS),'Frozen classifier')
    src=provenance()
    prepared=l.learn.p.ready()
    atlas=l.peaks.Atlas(l.learn.load(l.SITE,'phone'))
    edges=l.links(l.learn.p.train(l.SITE,prepared))
    engine=(atlas,edges,joblib.load(l.WEIGHTS),lock['policies'][lock['chosen']])
    files=cache.ready('phone')
    models=train.load('phone')
    rows=defaultdict(list)
    trials=Counter()
    turns=Counter()
    slices=defaultdict(list)
    route=[]
    groups={}
    for site in SITES:
        for i in range(evl.c.infer.rec.N[site]):
            a=cache.load(site,i,'phone',files)
            out,active=views(a,models,engine,site,i,prepared)
            trials.update(walks=1,active=int(active),frames=len(a['t']),applied=len(a['t'])*int(active))
            y=ev.truth(site,i)
            for k,x in out.items():
                rows[k].append(ev.evaluate(a['t'],x,y,a['origin']))
                turns[k]+=int(np.count_nonzero(np.diff(x[:,2])))
            change=np.diff(y[:,3])!=0
            subset_mask=np.full(len(change),active)
            slices['active'].append(subset_mask)
            slices['change'].append(change&subset_mask)
            slices['same'].append(~change&subset_mask)
            slices['other'].append(~subset_mask)
            order=ev.points(y)
            route.extend([groups.setdefault((site,min(order,order[::-1])),len(groups))]*len(change))
        print(site,trials,flush=True)
    data={k:np.vstack(v) for k,v in rows.items()}
    ref=read('results-phone')
    report={}
    for k,x in data.items():
        root=k.split('_')[0]
        base=data[root]
        s=ev.tables(x)
        if root==k:
            check(s==ref['values'][root]['scores'],'Reference not reproduced')
        cuts={name:subset(x,base,np.concatenate(masks)) for name,masks in slices.items()}
        check(cuts['active']['n']==144 and cuts['change']['n']==32 and cuts['same']['n']==112,
              'Selection changed')
        check(np.array_equal(x[np.concatenate(slices['other'])],base[np.concatenate(slices['other'])]),
              'Unexpected change in unaffected records')
        report[k]=dict(scores=s,subsets=cuts,switches=turns[k],paired=ev.paired(base,x,np.array(route)))
        print(k,s['floor_count'],s['pass5'],s['pass3'],turns[k],cuts['active'],flush=True)
    check(trials==dict(walks=63,active=12,frames=56533,applied=15101) and len(groups)==25 and
          len(route)==691 and cache.ready('phone')==files and l.learn.p.ready()==prepared and
          src==provenance(),'Changed coverage')
    save('arrival',dict(source=src,trials=trials,routes=len(groups),values=report))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
