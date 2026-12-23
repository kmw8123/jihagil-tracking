"""Run frozen consensus policy before reading any validation label."""
from collections import defaultdict,Counter
import numpy as np
from segment_motion import prepare as prev
from . import score as sc,stamp,save,read,SITES,check
from .consensus import predict

STREAMS=('none_full','none_none','sparse_sparse','full_full','research')


def version():
    return sc.version()|stamp('scores.json misses.json COAST.md CONSENSUS.md coast.py consensus.py rejoin.py '
            '../segment_motion/prepare.py ../segment_motion/streams.json ../history_rank/metrics.json')


def replay(data,mode,history):
    if mode=='research':
        np.testing.assert_allclose(data['t'],history['t'],rtol=0.,atol=1.e-6)
        np.testing.assert_allclose(data['origin'],history['origin'],rtol=0.,atol=1.e-8)
        a,v,z,q=[history[k] for k in ('ranked','rv','z','score')]
    else:
        a=data[mode]
        v=data[mode.split('_')[0]+'_v']
        z=data[mode+'_z']
        q=data[mode+'_q']
    view,accepted,calls=predict(a,v,z,q)
    n=len(a)//2
    k=(n+1)//2
    sliced=predict(a[:n],v[:n],z[:k],q[:k])[0]
    np.testing.assert_allclose(sliced,view[:n],rtol=0.,atol=1.e-7)
    stats=sc.e.ev.motion(a,view)
    stats.update(cuts=1,groups=accepted,requests=calls,
                 moved=int((np.linalg.norm(view[:,:2]-a[:,:2],axis=1)>.1).sum()))
    return {'masked':a,'rejoin':view},stats


def main():
    src=version()
    index=sc.r.ready()
    meta=prev.ready()
    ref=read('scores')['scores']
    counts=defaultdict(Counter)
    forecasts=defaultdict(list)
    for s in SITES:
        for i in range(sc.r.infer.rec.N[s]):
            data=sc.r.load(s,i,index)
            history=prev.load(s,i,meta)
            for name in STREAMS:
                screens,d=replay(data,name,history)
                forecasts[name].append((s,i,data['t'],data['origin'],False,screens))
                counts[name].update(d)
        print(s,len(forecasts['research']),flush=True)
    check(src==version() and index==sc.r.ready() and meta==prev.ready(),'Changed inputs')
    groups={}
    alt=read('../history_rank/metrics')['modes']['research']
    for mode in STREAMS:
        z=sc.e.group([sc.e.row(*a) for a in forecasts[mode]])
        z['scores']['original']=z['scores'].pop('masked')
        z['paired']=z['paired']['rejoin']
        z['motion']=counts[mode]
        base=ref[mode] if mode!='research' else alt['scores'][alt['primary']]
        check(all(z['scores']['original'][k]==base[k] for k in ('pass3','pass5','floor_count','changes_joint')),
              'Control changed')
        groups[mode]=z
        d=z['scores']['rejoin']
        print(mode,d['pass3'],d['pass5'],d['changes_joint'],z['paired']['5'],counts[mode],flush=True)
    save('rejoin',dict(source=src,groups=groups))


if __name__=='__main__':
    main()
