"""Post-hoc comparisons of fixed outputs. No model selection."""
from collections import Counter
import numpy as np
from route_transfer.evaluate import truth, evaluate, success
from . import predict, train
from .train import HERE,jsonfile,digest,dump


def main():
    predict.frozen()
    scores=jsonfile(HERE/'scores.json')
    buckets={k:Counter() for k in ('gain','loss','both_bad','both_good')}
    for year in train.YEARS:
        for i in range(predict.infer.rec.N[year]):
            with np.load(predict.dest(year,i),allow_pickle=False) as f:
                w=dict(f)
            t=w['t']
            y=truth(year,i)
            ix=t.searchsorted(y[1:,0],side='right')-1
            h={k:evaluate(t,w[k],y,w['origin']) for k in predict.ARMS}
            on,off,gate=(success(h[k]) for k in ('on','off','gate'))
            delta=np.linalg.norm(w['on'][:,:2]-w['gate'][:,:2],axis=1)
            for j,k in enumerate(ix):
                name=('both_good' if gate[j] else 'loss') if on[j] else (
                    'gain' if gate[j] else 'both_bad')
                before=k-10
                earlier=k-20
                buckets[name].update(n=1,off_correct=int(off[j]),
                    level_changed=int(w['on'][k,2]!=w['gate'][k,2]),
                    wrong_gate_level=int(h['gate'][j,1]!=1),
                    level_transition=int(h['on'][j,2]),
                    gate_over10=int(h['gate'][j,0]>10.),
                    different_5s=int(before>=0 and delta[before]>=1.),
                    different_10s=int(earlier>=0 and delta[earlier]>=1.),
                    apart_5m=int(delta[k]>=5.),apart_10m=int(delta[k]>=10.))
    for k in ('gain','loss'):
        if buckets[k]['n']!=scores['paired']['on_gate']['5'][k]:
            raise ValueError('Paired results inconsistent')
        print(k,dict(buckets[k]))
    dump(HERE/'effects.json',dict(buckets=buckets,source={k:digest(HERE/k) for k in ('effects.py','scores.json')}))


if __name__=='__main__':
    main()
