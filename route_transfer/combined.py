"""End-to-end comparison from frozen proposals. Select no checkpoint or model using a truth label."""
from collections import defaultdict,Counter
import numpy as np
from threadpoolctl import threadpool_limits
from magnetic_visits.strata import recent
from . import evaluate as ev,levels,infer,site17,online_check,handoff
from .train import HERE,p,code,dump,jsonfile


def version():
    return levels.version()|code('levels.json','combined.py','handoff.py','../magnetic_visits/strata.py')


def project(w,a,mode,keys,bank,enabled):
    s=a['s']
    screen,_=online_check.replay(mode,s,a['v'],a)
    view=screen.copy()
    controller=handoff.FloorDisplay(enabled)
    data=levels.support(screen,a['v'],w,keys,bank) if enabled else None
    for i,(x,y,level) in enumerate(screen):
        if not np.isfinite(screen[i]).all():
            controller.update(None)
            continue
        witness=None
        if enabled and data['live'][i] and data['agree'][i] and abs(complex(x,y)-data['target'][i])<=5.:
            witness=data['f'][i]
        view[i,2]=controller.update(level,witness)
    test=levels.defer(screen,data,'handoff') if enabled else screen
    np.testing.assert_array_equal(test,view)
    return view


def summarize(left,right):
    return dict(n=len(left),base=int(ev.success(left).sum()),final=int(ev.success(right).sum()),
                floor=int(right[:,1].sum()),pass3=int(ev.success(right,3.).sum()))


def run(mode,files,ref):
    outside=mode=='external'
    pri=p.ready()
    ext=site17.ready()
    rows=[]
    ids={}
    groups=[]
    masks=defaultdict(list)
    counts=Counter()
    for site in (site17.SITES if outside else p.YEARS):
        train=site17.training(site,ext) if outside else p.train(site,pri)
        cover=None
        if mode!='phone':
            keys=levels.h.channels(train)
            bank=levels.h.join([levels.h.marker(w,keys) for w in train])
            multi=len(np.unique(bank['floor']))>1
        else:
            keys=bank=None
            multi=False
        count=len(site17.codes(site,'validation')) if outside else infer.rec.N[site]
        if outside:
            series=site17.validation(site,ext)
        for i in range(count):
            a=infer.get(site,i,mode,files)
            if outside:
                _,w=next(series)
                weak=not bool(w['gyro'])
            else:
                job=site,'validation',i
                w=p.load(job,pri) if multi else None
                with np.load(p.pm.cache(job,'full'),allow_pickle=False) as f:
                    weak=not bool(f['pressure'])
            if w is not None:
                np.testing.assert_array_equal(w['t'],a['t'])
                if 'mark' in w or 'POSI' in w:
                    raise ValueError('Marker leakage')
            view=project(w,a,mode,keys,bank,multi and weak)
            counts.update(walks=1,ticks=len(view),enabled=int(multi and weak))
            # Measured labels are opened only after this walk finishes.
            y=ev.truth(site,i)
            left=ev.evaluate(a['t'],a['s'],y,a['origin'])
            right=ev.evaluate(a['t'],view,y,a['origin'])
            rows.append((left,right))
            if cover is None:
                cover=ev.coverage.Coverage(train,a['origin'])
            for k,m in ev.labels(site,y,cover).items():
                masks[k].append(m)
            if not outside:
                with np.load(infer.rec.source(site,i),allow_pickle=False) as f:
                    masks['gap30'].append(~recent(y[1:,0],f['GNSS'],30.))
            masks['weak_device'].append(np.full(len(left),weak))
            masks['strong_device'].append(np.full(len(left),not weak))
            masks['single_level'].append(np.full(len(left),not bool(left[:,2].any())))
            masks['multi_level'].append(np.full(len(left),bool(left[:,2].any())))
            for name in (site17.SITES if outside else p.YEARS):
                masks[name].append(np.full(len(left),name==site))
            key=ev.points(y)
            groups.extend([ids.setdefault((site,min(key,key[::-1])),len(ids))]*len(left))
    left,right=[np.vstack(a) for a in zip(*rows,strict=True)]
    counts['routes']=len(ids)
    previous=ev.tables(left)
    current=ev.tables(right)
    if current!=ref or previous!=jsonfile(HERE/'metrics.json')['modes'][mode]['scores']['baseline']:
        raise ValueError('Control mismatch')
    by={}
    for k,x in masks.items():
        m=np.concatenate(x)
        by[k]=summarize(left[m],right[m])
    paired=ev.paired(left,right,np.array(groups))
    print(mode,dict(counts),previous['pass5'],current['pass5'],paired['5'],by.get('gap30'),flush=True)
    return dict(counts=counts,base=previous,scores=current,paired=paired,groups=by)


def main():
    src=version()
    files=infer.frozen()
    levels_report=jsonfile(HERE/'levels.json')['modes']
    phone=jsonfile(HERE/'online.json')['modes']['phone']['scores']
    reports={}
    for mode in infer.MODES:
        ref=phone if mode=='phone' else levels_report[mode]['results']['handoff']['scores']
        reports[mode]=run(mode,files,ref)
    if src!=version() or files!=infer.frozen():
        raise ValueError('Rebuild comparisons')
    dump(HERE/'combined.json',dict(source=src,modes=reports))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
