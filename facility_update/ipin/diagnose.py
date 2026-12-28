"""Post hoc attribution on locked displays. No estimator changes or threshold search."""
from collections import Counter
from hashlib import sha256
from math import sqrt
from zipfile import ZipFile
import numpy as np

from .predict import ARMS, HERE, replay, geometry, registered, src, read, sha, check, pins
from .score import allocations
from tracking.train import xy
from unseen_site.metrics import score


def components(actual, displayed):
    length=float(abs(abs(actual)-abs(displayed)))
    total=float(abs(displayed-actual))
    return total,length,sqrt(max(0.,total**2-length**2))


def context(centres, target, shown):
    def nearby(z):
        return {k for k,v in centres.items() if abs(z-v)<=5}
    a,b=nearby(target),nearby(shown)
    if not a:
        return 'no_nearby_truth'
    if not b:
        return 'display_away'
    return 'overlap' if a&b else 'disjoint'


def layer_centres(site,layers,start):
    with ZipFile(src.RAW/'heldout_sources'/(src.PACKAGE+'.zip')) as file:
        name=src.PACKAGE+'/02-Supplementary_Materials/Maps/calib_mapa_'+site+'.cal'
        rows=[x.split() for x in file.read(name).decode('latin1').splitlines()
              if x.strip() and not x.startswith('%')]
    refs={}
    for _,f,_,lat,lon,rot,_ in zip(*rows,strict=True):
        centre=complex(*xy(np.array([[0,float(lat),float(lon)]]),start[1:3])[0])
        refs[int(f)]=(centre,np.exp(1j*np.radians(float(rot))),0,0)
    return registered(layers,refs,True)


def outcome(base,new,level):
    if not level:
        return 'wrong_floor'
    return ('both_hit' if new else 'lost') if base else ('gained' if new else 'both_miss')


def separate(t,tracks,events,truth,centres,arm):
    base,trial=tracks[ARMS[0]],tracks[arm]
    y=truth[1:]
    a=score(t,base,truth)
    b=score(t,trial,truth)
    check(np.isfinite(a[:,0]).all() and np.isfinite(b[:,0]).all() and
          np.array_equal(a[:,1],b[:,1]), 'Unexpected missing or changed level')
    coords=xy(y,truth[0,1:3])
    target=coords[:,0]+1j*coords[:,1]
    at=t.searchsorted(y[:,0],side='right')-1
    check((at>=0).all(),'Unexpected coverage')
    points=[x[at,0]+1j*x[at,1] for x in (base,trial)]
    times=np.flatnonzero(events)
    last=t[times].searchsorted(y[:,0],side='right')-1
    phase=allocations(t,events,truth)
    rows=[]
    early_context=[]
    first={}
    for i,slot in enumerate(last):
        if slot<0:
            continue
        event=times[slot]
        if phase[i]==1:
            if slot not in first:
                first[slot]=i
                old=trial[event-1,2] if event>0 else truth[0,3]
                new=trial[event,2]
                common={k:v for k,v in centres[new].items() if k in centres[old] and
                        (arm=='with_shafts' or not k.startswith('shaft_'))}
                flag=context(common,target[i],points[1][i]) if b[i,1] else 'wrong_floor'
                early_context.append(flag)
                if b[i,1]:
                    first[(slot,'zone')]=flag
            continue
        check(phase[i]==2,'Unexpected time bin')
        state=outcome(a[i,0]<=5,b[i,0]<=5,b[i,1])
        row=dict(state=state)
        rows.append(row)
        if state=='wrong_floor':
            continue
        if slot not in first:
            row['reason']='no_early_mark'
            continue
        j=first[slot]
        if not b[j,1] or not np.all(y[j:i+1,3]==y[i,3]):
            row['reason']='different_level'
            continue
        row['reason']='early_miss' if b[j,0]>5 else 'early_hit'
        row['zone']=first[(slot,'zone')]
        row['base_hit']=bool(a[j,0]<=5)
        row['early_delta']=float(b[j,0]-a[j,0])
        vec=target[i]-target[j]
        row['before'],row['after']=[components(vec,x[i]-x[j]) for x in points]
        row['event']=int(slot)
    return rows,early_context


def median(v):
    return round(float(np.median(v)),3) if v else None


def breakdown(values):
    rows=[r for r in values if 'after' in r]
    def describe(k):
        return dict(zip(('vector_error_m','length_m','angular_m'),
                        [median([r[k][i] for r in rows]) for i in range(3)]))
    return dict(count=len(values),early=dict(Counter(r['reason'] for r in values)),
        usable=len(rows),different_event_groups=len({r['event'] for r in rows}),
        early_zones=dict(Counter(r['zone'] for r in rows)),
        early_baseline_hits=sum(r['base_hit'] for r in rows),
        early_new_worse=sum(r['early_delta']>0 for r in rows),
        early_new_minus_base_m=median([r['early_delta'] for r in rows]),
        vector_error_grew=sum(r['after'][0]>r['before'][0] for r in rows),
        angular_larger=sum(r['after'][2]>r['after'][1] for r in rows),
        length_larger=sum(r['after'][1]>r['after'][2] for r in rows),
        baseline=describe('before'),candidate=describe('after'))


def verified(lock,layers):
    """Re-use immutable outputs when a facility update was impossible.

    The original full prediction batch, including all three arms of every
    unchanged trajectory, must hash to exactly the same bytes before scoring.
    """
    check(lock['source']==pins(),'Source change')
    index=read(src.HERE/'sealed.json')['hashes']
    data=[]
    h=sha256()
    for site,f in src.files(src.EVAL):
        pressure=bool(np.isfinite(src.view(site,f)['p']).any())
        if not pressure or len(layers[site])==1:
            filename=src.CACHE/('sealed-'+site+'-'+f.name)
            check(sha(filename)==index[filename.name],'Changed track')
            with np.load(filename,allow_pickle=False) as saved:
                t=saved['t']
                original=saved[ARMS[0]]
            tracks={key:original for key in ARMS}
            events=np.zeros(len(t),dtype=bool)
        else:
            t,tracks,events,_=replay(site,f,index,layers[site],False)
        for array in (t,events,*tracks.values()):
            h.update(np.ascontiguousarray(array).tobytes())
        data.append((site,f,t,tracks,events,pressure))
    check(len(data)==9 and h.hexdigest()==lock['cohort_prediction'] and
          lock['source']==pins(),'Unsealed prediction')
    return data


def evaluate():
    lock=read(HERE/'locked.json')
    layers,hashes=geometry()
    check(hashes==lock['public_maps'],'Plan changed')
    data=verified(lock,layers)
    from unseen_site.source import label
    summary=read(HERE/'summary.json')['scores']
    results={}
    for arm in ARMS[1:]:
        rows=[]
        contexts=[]
        for walk,(site,f,t,tracks,events,_) in enumerate(data):
            if not events.any():
                continue
            truth=label(f)
            centres=layer_centres(site,layers[site],truth[0])
            q,flags=separate(t,tracks,events,truth,centres,arm)
            for r in q:
                if 'event' in r:
                    r['event']=(walk,r['event'])
            rows.extend(q)
            contexts.extend(flags)
        totals=Counter(r['state'] for r in rows)
        late=summary[arm]['after_10s']
        check(len(rows)==late['points'] and totals['lost']==late['loss'] and
              totals['gained']==late['gain'] and totals['wrong_floor']==late['points']-late['floor'],
              'Different paired support')
        good=[r for r in rows if r['state']!='wrong_floor']
        results[arm]=dict(late=dict(totals),first_event_marks=dict(Counter(contexts)),
            events_without_early_mark=sum(v['updates'] for v in lock['sensors'].values())-len(contexts),
            correct_floor=breakdown(good),
            **{k:breakdown([r for r in good if r['state']==k]) for k in ('lost','gained','both_miss')})
    return dict(post_hoc=True,independent=False,
        sha256={k:sha(HERE/k) for k in ('locked.json','summary.json','diagnose.py','POST.md')},
        results=results)


if __name__=='__main__':
    report=evaluate()
    src.save_json(HERE/'attribution.json',report)
    for key,v in report['results'].items():
        print(key,v['late'],v['lost'])
