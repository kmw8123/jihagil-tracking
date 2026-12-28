"""Post-result signal availability and long lines, never passed to the estimators."""
from .run import (HOME,ARMS,threadpool_limits,replay,screen,p,sm,check,np,Counter)
from scipy.ndimage import binary_opening
from unseen_site.metrics import score


def long_lines(d):
    # At least 5 m on the existing 12 cm raster, along a cardinal or diagonal
    # axis. This does not distinguish walls from long non-wall strokes.
    m=int(np.ceil(5/sm.CELL))+1
    n=int(np.ceil(5/sm.CELL/np.sqrt(2)))+1
    shapes=[np.ones((m,1),bool),np.ones((1,m),bool),np.eye(n,dtype=bool),
            np.fliplr(np.eye(n,dtype=bool))]
    layers={}
    for k,grid in d[0].items():
        lines=np.zeros_like(grid,dtype=bool)
        for shape in shapes:
            lines|=binary_opening(grid<=0,structure=shape)
        layers[k]=~lines
    return layers,d[1],{}


def delayed(t,levels,prev,goal,start,now,end):
    j=int(t.searchsorted(now,side='right'))-1
    if j<0 or now-t[j]>.501 or not np.isfinite(levels[j]):
        return 'missing',None,False
    if levels[j]==goal:
        return 'right',None,False
    kind='still_previous' if levels[j]==prev else 'other'
    before=bool(np.any((t>start)&(t<=now)&(levels==goal)))
    observed=np.flatnonzero((t>now)&(t<=now+12)&(t<end)&(levels==goal))
    if not len(observed):
        late='short_window' if min(end,t[-1])<=now+12 else 'not_within_12'
    else:
        dt=t[observed[0]]-now
        late='within_2' if dt<=2 else ('within_5' if dt<=5 else 'within_12')
    return kind,late,before


def analyze():
    from .run import sources
    lock=p.read(HOME/'sealed.json')
    check(sources()==lock['source'],'Inputs changed')
    main=p.read(HOME/'summary.json')
    check(main['locked_sha256']==p.sha(HOME/'sealed.json'),'Previous score not locked')
    current,runs=replay()
    check(current==lock,'Unmatched predictions')
    from unseen_site.source import label
    flags={k:Counter() for k in ('pressure','absent')}
    tallies={k:Counter() for k in ARMS}
    for site,f,t,displays,events,approvals,_ in runs:
        w=p.src.view(site,f)
        if site!='CAR':
            d=long_lines(sm.load_map(site,w['start']))
            for key in ARMS:
                counts=screen.inspect(d,displays['radio'],displays[key])
                tallies[key].update({k:v for k,v in counts.items() if k.endswith('_ink')})
        marks=label(f)
        level=displays['settled'][:,2]
        results={k:score(t,displays[k],marks) for k in ARMS}
        for i in np.flatnonzero(np.diff(marks[:,3])):
            start,now=marks[i,0],marks[i+1,0]
            end=marks[i+2,0] if i+2<len(marks) else np.inf
            cut=int(t.searchsorted(now,side='right'))
            pressure=bool(np.isfinite(w['p'][:cut+1]).any())
            bucket=flags['pressure' if pressure else 'absent']
            kind,late,before=delayed(t,level,marks[i,3],marks[i+1,3],start,now,end)
            bucket['total']+=1
            bucket[kind]+=1
            if late is not None:
                bucket[late]+=1
                bucket['target_seen_then_lost']+=int(before)
            for k,a in results.items():
                bucket[k+'_5m']+=int(a[i,0]<=5 and a[i,1])
    check(sum(v['total'] for v in flags.values())==39 and
          sum(v['right'] for v in flags.values())==14,'Different first-mark coverage')
    for k in ARMS:
        check(sum(v[k+'_5m'] for v in flags.values())==main['scores'][k]['first']['hit5'],
              'Different hit count')
        check(all(n<=lock['walls'][k].get(key,0) for key,n in tallies[k].items()),
              'Non-ink pixel in long line')
    return dict(post_hoc=True,independent=False,sites_for_long_lines=['UJITI','UJIUB'],
                sha256={k:p.sha(HOME/k) for k in ('summary.json','sealed.json','posthoc.py')},
                first=flags,long_lines=tallies)


if __name__=='__main__':
    with threadpool_limits(1):
        result=analyze()
        p.src.save_json(HOME/'posthoc.json',result)
        print(result['first'],result['long_lines'])
