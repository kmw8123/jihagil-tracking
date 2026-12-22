"""Try a surveyed transition and repeated radio agreement before changing the display floor."""
from collections import Counter,defaultdict,deque
import numpy as np
from threadpoolctl import threadpool_limits
from level_sequence import consensus as radio
from signal_sequence import history as h
from . import policy,online,motion,infer,site17,evaluate as ev
from .train import HERE,code,p,dump,jsonfile

MODES=('research','external')
SETTLE=('settled','return_guard','sustained','witnessed')
DEFER=('handoff','delay','brief','broad','debounce')
VARIANTS=('baseline','main','no_pair','wider','always')+SETTLE+DEFER


def version():
    return motion.version()|code('motion.json','online.json','LEVELS.md','SETTLE.md','HANDOFF.md','levels.py',
            '../level_sequence/consensus.py','online.py','online_check.py','STREAM.md')


def pairs(rows):
    transitions=defaultdict(set)
    for w in rows:
        levels=w['mark'][:,3]
        for i in np.flatnonzero(abs(np.diff(levels))==1):
            x,y=w['z'][i:i+2]
            a,b=levels[i:i+2]
            transitions[a,b].add((x,y))
            transitions[b,a].add((y,x))
    return {key:np.asarray(sorted(values,key=lambda q:(q[0].real,q[0].imag,q[1].real,q[1].imag)))
            for key,values in transitions.items()}


def support(s,v,w,keys,bank):
    # Ignore missing estimates, leaving no state spanning the gap.
    tmp=s.copy()
    tmp[~np.isfinite(tmp).all(1)]=0.
    return radio.propose(w,v,tmp,'full',keys,bank)


def passage(trail,z,links):
    if links is None or not trail:
        return False
    origins=links[abs(links[:,1]-z)<=8.,0]
    if not len(origins):
        return False
    return bool((abs(np.asarray(trail)[:,None]-origins)<=12.).any())


def defer(s,obs,variant):
    out=s.copy()
    shown=pending=evidence=None
    seen=-100
    start=0
    for i,(z,level) in enumerate(zip(policy.xy(s),s[:,2],strict=True)):
        if not np.isfinite(z) or not np.isfinite(level):
            shown=pending=evidence=None
            seen=-100
            continue
        if shown is None:
            shown=level
        live=obs['live'][i] and obs['agree'][i]
        if live and abs(obs['target'][i]-z)<=(10. if variant=='broad' else 5.):
            evidence=obs['f'][i]
            seen=i
        if level==shown or abs(level-shown)!=1:
            shown=level
            pending=None
        else:
            if pending!=level:
                pending=level
                start=i
            age=i-start
            keep=evidence==shown and i-seen<=4 and age<(6 if variant=='brief' else 20)
            if variant=='delay':
                keep=age<4
            elif variant=='debounce':
                keep=keep or age<2
            if not keep:
                shown=level
                pending=None
        out[i,2]=shown
    return out


def overlay(s,obs,links,variant):
    if variant in DEFER:
        return defer(s,obs,variant)
    if variant not in VARIANTS[1:]:
        raise ValueError('Invalid correction rule')
    out=s.copy()
    trail=deque(maxlen=90)
    pending=deque(maxlen=7)
    active=previous=None
    until=again=rejects=since=0
    prior=None
    witness=False
    for i,(z,level) in enumerate(zip(policy.xy(s),s[:,2],strict=True)):
        if not np.isfinite(z) or not np.isfinite(level) or previous!=level:
            trail.clear()
            pending.clear()
            active=None
            rejects=0
            again=i
            since=i
            witness=False
            prior=previous
            previous=level if np.isfinite(z) and np.isfinite(level) else None
            if previous is not None:
                trail.append(z)
            continue
        f=obs['f'][i]
        seen=obs['live'][i] and obs['agree'][i]
        local=abs(obs['target'][i]-z)<=(10. if variant=='wider' else 5.)
        if seen and local and f==level:
            witness=True
        wait=variant in SETTLE and i-since<40 and (variant!='return_guard' or f==prior)
        valid=(seen and local and abs(f-level)==1 and not wait and
               (variant!='witnessed' or witness))
        pending.append(f if valid else None)
        if active is not None:
            rejects=rejects+1 if seen and f!=active else 0
            if valid and f==active:
                until=i+30
            if rejects>=3 or i>until:
                active=None
                pending.clear()
                again=i+20
        elif valid and i>=again and pending.count(f)>=(6 if variant=='sustained' else 3):
            if variant=='no_pair' or passage(trail,z,links.get((level,f))):
                active=f
                until=i+30
                rejects=0
        if active is not None:
            out[i,2]=active
        trail.append(z)
    return out


def stats(s,view):
    if not np.array_equal(s[:,:2],view[:,:2],equal_nan=True) or not np.array_equal(
            np.isfinite(s),np.isfinite(view)):
        raise ValueError('Modified the position or missing masks')
    f=view[:,2]
    changed=back=long_back=0
    hist=deque(maxlen=60)
    short=deque(maxlen=20)
    for x in f:
        if not np.isfinite(x):
            hist.clear()
            short.clear()
            continue
        if hist and hist[-1]!=x:
            changed+=1
            back+=int(x in short)
            long_back+=int(x in hist)
        hist.append(x)
        short.append(x)
    valid=np.isfinite(f)
    base=s[:,2]
    active=valid&(base!=f)
    end=np.flatnonzero(active&~np.r_[active[1:],False])
    matched=sum(int(i+1<len(f) and base[i+1]==f[i]) for i in end)
    return Counter(ticks=len(f),altered=int(active.sum()),switches=changed,returns=back,
                   returns30=long_back,episodes=len(end),confirmed=matched)


def evaluate(mode,files,ref):
    outside=mode=='external'
    ext=site17.ready()
    pri=p.ready()
    scores=defaultdict(list)
    counts=defaultdict(Counter)
    walks=checks=enabled=0
    ids={}
    groups=[]
    for site in (site17.SITES if outside else p.YEARS):
        rows=site17.training(site,ext) if outside else p.train(site,pri)
        keys=h.channels(rows)
        bank=h.join([h.marker(w,keys) for w in rows])
        links=pairs(rows)
        multi=np.unique(bank['floor']).size>1
        if outside:
            series=(w for name,w in site17.validation(site,ext))
        else:
            series=(p.load((site,'validation',i),pri) for i in range(infer.rec.N[site]))
        for i,w in enumerate(series):
            if 'mark' in w or 'POSI' in w:
                raise ValueError('Unexpected label')
            a=infer.get(site,i,mode,files)
            np.testing.assert_array_equal(a['t'],w['t'])
            v=a['v']
            s=motion.choose(a['s'],v,a,mode)[0][online.POLICY[mode]]
            if outside:
                weak=not bool(w['gyro'])
            else:
                with np.load(p.pm.cache((site,'validation',i),'full'),allow_pickle=False) as f:
                    weak=not bool(f['pressure'])
                    np.testing.assert_array_equal(f['t'],w['t'])
            views={'baseline':s}
            if multi:
                d=support(s,v,w,keys,bank)
                n=len(s)//2
                short=support(s[:n],v[:n],infer.truncate(w,n),keys,bank)
                for field in d:
                    np.testing.assert_allclose(short[field],d[field][:n],rtol=0,atol=1.e-7)
                checks+=1
                enabled+=int(weak)
            for name in VARIANTS[1:]:
                if multi and (weak or name=='always'):
                    views[name]=overlay(s,d,links,name)
                    np.testing.assert_array_equal(overlay(s[:n],short,links,name),views[name][:n])
                else:
                    views[name]=s
            # Open the markers only after every screen has been finalized.
            y=ev.truth(site,i)
            key=ev.points(y)
            groups.extend([ids.setdefault((site,min(key,key[::-1])),len(ids))]*(len(y)-1))
            for name,x in views.items():
                counts[name].update(stats(s,x))
                scores[name].append(ev.evaluate(w['t'],x,y,a['origin']))
            walks+=1
    matrices={k:np.vstack(rows) for k,rows in scores.items()}
    before=matrices['baseline']
    results={}
    for key,x in matrices.items():
        level=x[:,1].astype(bool)
        prev=before[:,1].astype(bool)
        score=ev.tables(x)
        row=dict(scores=score,motion=counts[key],changes=ev.paired(before,x,np.array(groups)),
                 level_gain=int((level&~prev).sum()),level_loss=int((prev&~level).sum()),
                 first_floor=int((level&(x[:,2]==1)).sum()))
        results[key]=row
        print(mode,key,score['pass3'],score['pass5'],score['floor_count'],score['changes_joint'],
              row['first_floor'],dict(counts[key]),flush=True)
    if results['baseline']['scores']!=ref['scores'] or walks!=ref['walks']:
        raise ValueError('Baseline changed')
    return dict(walks=walks,checks=checks,enabled=enabled,routes=len(ids),results=results)


def main():
    source=version()
    files=infer.frozen()
    ref=jsonfile(HERE/'online.json')['modes']
    data={m:evaluate(m,files,ref[m]) for m in MODES}
    if source!=version() or files!=infer.frozen():
        raise ValueError('Inputs changed')
    dump(HERE/'levels.json',dict(source=source,modes=data))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
