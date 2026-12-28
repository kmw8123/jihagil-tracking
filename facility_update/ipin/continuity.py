"""Post hoc only. Separate early wrong floor from intervening survey changes."""
from collections import Counter
import numpy as np

from .diagnose import (geometry, verified, layer_centres, ARMS, HERE, read, sha, src, xy,
                       allocations, components, context, median, check, score)


def gaps(t,tracks,events,truth,centres,arm):
    base,trial=tracks[ARMS[0]],tracks[arm]
    y=truth[1:]
    a,b=[score(t,track,truth) for track in (base,trial)]
    coords=xy(y,truth[0,1:3])
    target=coords[:,0]+1j*coords[:,1]
    at=t.searchsorted(y[:,0],side='right')-1
    display=[x[at,0]+1j*x[at,1] for x in (base,trial)]
    times=np.flatnonzero(events)
    last=t[times].searchsorted(y[:,0],side='right')-1
    phase=allocations(t,events,truth)
    lost=np.flatnonzero((phase==2)&(a[:,1]==1)&(a[:,0]<=5)&(b[:,0]>5))
    for k in lost:
        slot=last[k]
        event=times[slot]
        early=np.flatnonzero((last==slot)&(phase==1))
        if not len(early):
            continue
        j=early[0]
        if b[j,1] and np.all(y[j:k+1,3]==y[k,3]):
            continue
        old=trial[event-1,2] if event else truth[0,3]
        new=trial[event,2]
        shared={key:v for key,v in centres[new].items() if key in centres[old] and
                   (arm=='with_shafts' or not key.startswith('shaft_'))}
        reason='intervening_change' if b[j,1] else (
            'still_on_previous' if y[j,3]==old else 'other_floor')
        # Earliest observed checkpoint on the final contiguous reported level.
        first=k
        while first>j and y[first-1,3]==y[k,3] and b[first-1,1]:
            first-=1
        row=dict(slot=int(slot),reason=reason,early=bool(phase[first]==1),
                 first_is_loss=bool(first==k),zone=context(shared,target[first],display[1][first]),
                 base_hit=bool(a[first,0]<=5),new_hit=bool(b[first,0]<=5),
                 entry_error=[float(q[first,0]) for q in (a,b)])
        if first<k:
            row['vectors']=[components(target[k]-target[first],p[k]-p[first]) for p in display]
        yield row


def totals(rows):
    use=[x for x in rows if 'vectors' in x]
    return dict(n=len(rows),groups=len({x['slot'] for x in rows}),
        first_reason=dict(Counter(x['reason'] for x in rows)),
        same_floor_anchor_within_10s=sum(x['early'] for x in rows),
        first_same_floor_is_loss=sum(x['first_is_loss'] for x in rows),
        zone=dict(Counter(x['zone'] for x in rows)),
        early_hits=[sum(x[k] for x in rows) for k in ('base_hit','new_hit')],
        early_median_m=[median([x['entry_error'][a] for x in rows]) for a in range(2)],
        eligible_chords=len(use),
        medians_m=[[median([x['vectors'][a][i] for x in use]) for i in range(3)] for a in range(2)],
        vector_grew=sum(x['vectors'][1][0]>x['vectors'][0][0] for x in use),
        angle_larger=sum(x['vectors'][1][2]>x['vectors'][1][1] for x in use))


def audit():
    lock=read(HERE/'locked.json')
    layers,hashes=geometry()
    check(hashes==lock['public_maps'],'Plan changed')
    data=verified(lock,layers)
    from unseen_site.source import label
    summary=read(HERE/'attribution.json')['results']
    out={}
    for arm in ARMS[1:]:
        rows=[]
        for walk,(site,f,t,tracks,events,_) in enumerate(data):
            if events.any():
                truth=label(f)
                centres=layer_centres(site,layers[site],truth[0])
                for q in gaps(t,tracks,events,truth,centres,arm):
                    q['slot']=(walk,q['slot'])
                    rows.append(q)
        out[arm]=totals(rows)
        check(len(rows)==summary[arm]['lost']['early']['different_level'],'Unmatched losses')
    return dict(post_hoc=True,sha256={k:sha(HERE/k) for k in
                ('continuity.py','diagnose.py','attribution.json','locked.json')},results=out)


if __name__=='__main__':
    doc=audit()
    src.save_json(HERE/'continuity.json',doc)
    print(doc['results'])
