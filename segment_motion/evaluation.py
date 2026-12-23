"""Use received observations and the previous displays only, grade after prediction."""
import sys
from collections import Counter,defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from . import prepare as p,fit as tr,network as net,features as ft,read,save,check,stamp,SITES

h=p.h
ev=h.ev
MODES=('research','phone','external','policy')


def version():
    return p.version()|tr.version()|stamp('evaluation.py training.json model.json streams.json '
        '../route_transfer/online_check.py ../history_rank/estimator.py ../route_transfer/field.py '
        '../route_transfer/evaluate.py ../recorder_channels/evaluate.py ../paired/score.py '
        '../pressure_pair/display.py ../tracking/evaluate.py ../route_transfer/inputs.json')


def walks(mode):
    check(mode in MODES,'Bad mode')
    if mode in ('research','policy'):
        meta=p.ready()
        for s in SITES:
            if mode=='policy':
                docs,_,atlas,_,models=p.c.e.d.materials(s)
            for i in range(p.c.j.g.rec.N[s]):
                d=p.load(s,i,meta)
                if mode=='research':
                    a=dict(t=d['t'],s=d['early'],v=d['rv'],z=d['z'],score=d['score'])
                    previous,control=d['ranked'],d['grid']
                else:
                    q=h.infer.p.load((s,'validation',i),docs)
                    check(not {'POSI','mark','z'}&set(q),'Leaked reference')
                    w=h.infer.truncate(q,len(q['t']))
                    np.testing.assert_array_equal(w['t'],d['t'])
                    a=dict(t=d['t'],s=d['prior'],v=d['v'])
                    a.update(h.infer.rank(w,a['v'],a['s'][:,2],atlas,models,True))
                    j=len(d['t'])//2
                    short=h.infer.rank(h.infer.truncate(w,j),a['v'][:j],a['s'][:j,2],atlas,models,True)
                    for k,v in short.items():
                        np.testing.assert_allclose(v,a[k][:(j+1)//2],rtol=0.,atol=1.e-6)
                    previous=control=d['policy']
                yield s,i,a,control,previous,d['origin']
        check(meta==p.ready(),'Changed cache')
        return
    files=h.infer.frozen()
    model=h.train.load()
    for s,i,a,control in h.diagnose.inputs(mode,files):
        target=h.est.rank(model,a['s'],control,a['v'],a['z'],a['score'],mode!='phone')
        previous=h.est.adjust(a['s'],control,a['v'],*target,*h.CASES[h.MAIN[mode]])[0]
        yield s,i,a,control,previous,a['origin']
    check(files==h.infer.frozen(),'Changed baseline')


def predict(a,view,weights,radio,weight,n):
    k=(n+1)//2
    frame=ft.features(a['s'][:n],view[:n],a['v'][:n],a['z'][:k],a['score'][:k],radio)
    correction=net.offset(weights,frame)
    candidate=ft.apply(view[:n],correction,frame[-1],weight)
    full=ft.apply(view[:n],correction,frame[-1],1.)
    return dict(selected=candidate,full=full),correction,frame


def inputs(mode):
    if mode=='research':
        return walks(mode)
    from . import cache
    return cache.walks(mode)


def forecast(mode,weights,strength):
    radio=mode!='phone'
    records=[]
    counts=Counter()
    weight=strength['research' if radio else 'phone']
    for s,i,a,view,old,origin in inputs(mode):
        counts.update(walks=1,ticks=len(view))
        y,offset,frame=predict(a,view,weights,radio,weight,len(view))
        for n in (len(view)//2,len(view)//2+1):
            early,delta,_=predict(a,view,weights,radio,weight,n)
            np.testing.assert_allclose(offset[:n],delta,rtol=0.,atol=1.e-8)
            for name,path in y.items():
                np.testing.assert_allclose(path[:n],early[name],rtol=0.,atol=1.e-8,equal_nan=True)
            counts.update(cuts=1)
        counts.update(eligible=int(frame[3].sum()))
        records.append((s,i,a['t'],origin,dict(previous=old,base=view,**y)))
        if i==0:
            print(mode,s,flush=True)
    return records,counts


def grade(mode,records,counts):
    tables=defaultdict(list)
    motion=defaultdict(Counter)
    blocks=defaultdict(list)
    ids,groups={},[]
    for site,i,t,origin,views in records:
        y=ev.truth(site,i)
        way=ev.points(y)
        route=(site,min(way,way[::-1]))
        groups.extend([ids.setdefault(route,len(ids))]*(len(y)-1))
        changed=np.diff(y[:,3])!=0
        base=views['base']
        for k,x in views.items():
            motion[k].update(ev.motion(base,x))
            tables[k].append(ev.evaluate(t,x,y,origin))
        flags={'changed':changed,'same':~changed,'multi':np.full(len(changed),changed.any()),
               'single':np.full(len(changed),not changed.any())}
        if mode!='external':
            flags['hand']=np.full(len(changed),site in ('2018','2019'))
        for name,mask in flags.items():
            blocks[name].append(mask)
    joint={k:np.vstack(rows) for k,rows in tables.items()}
    scores={k:ev.tables(m) for k,m in joint.items()}
    groups=np.asarray(groups)
    paired={ref:{k:ev.paired(joint[ref],joint[k],groups) for k in ('selected','full')}
            for ref in ('previous','base')}
    subsets={}
    for key,rows in blocks.items():
        mask=np.concatenate(rows)
        if mask.any():
            subsets[key]={k:ev.tables(m[mask]) for k,m in joint.items()}
    if mode=='policy':
        ref=read('../pressure_pair/policy')['groups']['all']['scores']['policy']
        check(scores['previous']==scores['base'] and all(ref[k]==v for k,v in scores['base'].items()),
              'Different phone control')
    else:
        ref=read('../history_rank/metrics')['modes'][mode]['scores']
        check(ref[h.MAIN[mode]]==scores['previous'] and ref['baseline']==scores['base'],'Previous model changed')
    check(counts['walks']==len(records)==(9 if mode=='external' else 63) and
          counts['ticks']==(14739 if mode=='external' else 56533) and
          len(groups)==(607 if mode=='external' else 691),'Coverage changed')
    print(mode,[(k,a['pass3'],a['pass5'],a['changes_joint'],a['p90_m'],motion[k]['reverse'])
                for k,a in scores.items()],flush=True)
    return dict(counts=counts,scores=scores,subsets=subsets,paired=paired,routes=len(ids),motion=motion)


def main(mode):
    check(mode in MODES,'Unsupported input')
    src=version()
    if mode!='research':
        src|=stamp('cache.py input-'+mode+'.json')
    model,strength=tr.load()
    records,counts=forecast(mode,model,strength)
    result=grade(mode,records,counts)
    check(src==stamp(' '.join(src)),'Dependency changed')
    save('results-'+mode,dict(source=src,mode=mode,strength=strength,**result))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
