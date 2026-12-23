"""Post-forecast diagnostics, grouped by the last registered receiver clock."""
from collections import Counter,defaultdict
import numpy as np
from pressure_pair import evaluate as e
from tracking.train import xy
from . import replay as r,save,read,stamp,SITES,MODES,check

PATHS=(*MODES,*(first+'_'+last for first in MODES for last in MODES))
PAIRS=(('none','full'),('sparse','full'),('none_none','full_full'),
       ('none_full','full_full'),('sparse_sparse','full_full'),('none_none','none_full'),
       ('none_none','sparse_sparse'),('full_none','full_full'),('none_none','full_none'),
       ('full','full_full'),('sparse','sparse_sparse'),('none','none_none'),
       ('none_full','full_none'),('sparse_sparse','sparse_full'),('sparse_sparse','full_sparse'))


def version():
    return r.version()|stamp('screens.json score.py ../pressure_pair/evaluate.py ../route_transfer/evaluate.py '
          '../tracking/evaluate.py ../tracking/train.py ../paired/score.py ../recorder_channels/evaluate.py')


def last_age(pulse):
    if pulse.ndim!=1 or pulse.dtype!=bool:
        raise ValueError('Expected registered pulse')
    i=np.arange(len(pulse))
    last=np.maximum.accumulate(np.where(pulse,i,-1))
    return np.where(last<0,np.inf,(i-last)*.5)


def coverage(pulse):
    if pulse.ndim!=2 or pulse.shape[1]!=2 or pulse.dtype!=bool:
        raise ValueError('Invalid receiver')
    wifi,ble=[last_age(z) for z in pulse.T]
    a=np.minimum(wifi,ble)
    # Each pulse represents a half-open 0.5 second bucket ending now.
    return dict(recent=a<5.,older=(a>=5.)&(a<30.),silent=a>=30.,
                wifi=(wifi<5.)&(ble>=5.),beacon=(ble<5.)&(wifi>=5.),mixed=(wifi<5.)&(ble<5.))


def masks(d,ix,y):
    regions={k:v[ix] for k,v in coverage(d['full_pulse']).items()}
    restricted=coverage(d['sparse_pulse'])
    regions.update({'thin_'+k:restricted[k][ix] for k in ('recent','older','silent')})
    diff=np.diff(y[:,3])!=0
    regions.update(change=diff,same=~diff,all=np.ones(len(diff),bool))
    return regions


def summarize(rows):
    agg={k:np.vstack([row[1][k] for row in rows]) for k in PATHS}
    groups={k:np.concatenate([row[2][k] for row in rows]) for k in rows[0][2]}
    ids={}
    route=np.concatenate([np.full(len(w['all']),ids.setdefault(key,len(ids))) for key,_,w in rows])
    out={'scores':{k:e.stats(a) for k,a in agg.items()},'routes':len(ids)}
    pairs={}
    for ref,arm in PAIRS:
        pairs[ref+'-to-'+arm]=e.ev.paired(agg[ref],agg[arm],route)
    out['pairs']=pairs
    sections={}
    for k,mask in groups.items():
        if not mask.any():
            continue
        sections[k]={}
        for name,a in agg.items():
            z=a[mask]
            sections[k][name]=dict(n=len(z),pass5=int(e.ev.success(z).sum()),
                              pass3=int(e.ev.success(z,3.).sum()),floor=int(z[:,1].sum()))
    out['groups']=sections
    return out


def candidates(data,y,idx,first,second):
    # The latest second is a query start, not necessarily the tick of the marker.
    name=first+'_'+second
    j=idx//2
    actual=xy(y[1:],data['origin'])
    truth=actual[:,0]+1j*actual[:,1]
    q=data[name+'_q'][j]
    z=data[name+'_z'][j]
    valid=(data[first][2*j,2]==y[1:,3])&(data[first][idx,2]==y[1:,3])
    ok=(q>0)&valid[:,None]
    u=data[first+'_v'].cumsum()
    close=(abs(z+(u[idx]-u[2*j]-truth)[:,None])<=5.)&ok
    best=q.argmax(1)
    active=data[name+'_used'][idx]
    return Counter(n=len(y)-1,available=int(ok.any(1).sum()),top8=int(close.any(1).sum()),
            top1=int(close[np.arange(len(j)),best].sum()),accepted=int(active.sum()))


def main():
    src=version()
    index=r.ready()
    ref=read('../cross_support/metrics')['modes']
    rows=[]
    motion=defaultdict(Counter)
    proximity=defaultdict(Counter)
    positions=Counter()
    for s in SITES:
        for i in range(r.infer.rec.N[s]):
            data=r.load(s,i,index)
            y=e.ev.truth(s,i)
            ix=data['t'].searchsorted(y[1:,0],side='right')-1
            check((ix>=0).all() and (np.diff(ix)>0).all(),'Misaligned')
            scores={}
            for name in PATHS:
                a=data[name]
                scores[name]=e.markers(data['t'],a,y,data['origin'])
                motion[name].update(e.ev.motion(a,a))
                if '_' in name:
                    first,second=name.split('_')
                    proximity[name].update(candidates(data,y,ix,first,second))
                    np.testing.assert_array_equal(a[:,2],data[first][:,2])
            z=e.ev.points(y)
            rows.append(((s,min(z,z[::-1])),scores,masks(data,ix,y)))
            positions.update(walks=1,ticks=len(data['t']))
    result=summarize(rows)
    for k in MODES:
        a=ref[k]['scores']['guard']
        b=result['scores'][k]
        check(all(a[l]==b[l] for l in ('pass3','pass5','floor_count','changes_joint','wrong_xy_only')),
              'Different receiver baseline')
    check(version()==src and index==r.ready() and positions==dict(walks=63,ticks=56533),'Inputs changed')
    for k,x in result['scores'].items():
        print(k,x['pass3'],x['pass5'],x['floor_count'],x['changes_joint'],x['p90_m'],flush=True)
    for k,d in result['groups'].items():
        print(k,d['none']['n'],[d[j]['pass5'] for j in ('none_none','sparse_sparse','full_full')])
    save('scores',dict(source=src,counts=positions,proximity=proximity,motion=motion,**result))


if __name__=='__main__':
    main()
