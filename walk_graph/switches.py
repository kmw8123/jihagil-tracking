"""Post-hoc floor history grouped by consecutive survey marks. No truth in prediction."""
from collections import Counter
import numpy as np
from . import evaluate as e,read,stamp,check,save,SITES

MODES=('phone','research')


def version():
    return stamp('switches.py evaluate.py predict.py ../route_transfer/evaluate.py '
                 'stream-phone.json stream-research.json results-phone.json results-research.json')


def summarize(t,f,y):
    if (t.ndim!=1 or t.shape!=f.shape or not len(t) or not np.isfinite(t).all()
            or not np.allclose(np.diff(t),.5,rtol=0,atol=1.e-6) or not np.isfinite(f).all()
            or not np.isfinite(y[:,[0,3]]).all() or len(y)<2):
        raise ValueError('Invalid walk')
    end=t.searchsorted(y[1:,0],side='right')-1
    if end.min()<0 or np.any(np.diff(end)<=0) or np.any(y[1:,0]-t[end]>.501):
        raise ValueError('Misaligned marks')
    out=Counter(walks=1,changes=int((np.diff(f)!=0).sum()),tail=int((np.diff(f[end[-1]:])!=0).sum()))
    begin=0
    for last,a,b in zip(end,y[:-1,3],y[1:,3],strict=True):
        group='new' if a!=b else 'same'
        path=f[begin:last+1]
        delta=int((np.diff(path)!=0).sum())
        out[group+'_steps']+=delta
        out[group+'_n']+=1
        out[group+'_multi']+=int(delta>1)
        if f[last]==b:
            key='correct'
        elif a!=b:
            key='old' if f[last]==a else 'different'
        else:
            key='persisted' if path[0]!=a else 'departed'
        out[group+'_'+key]+=1
        if f[last]!=b:
            out[group+'_misses_with_change']+=int(delta>0)
            out[group+'_reached_then_left']+=int((path==b).any())
        begin=last
    return out


def validate(x,mode):
    a=read('results-'+mode)['values']['prior']
    for key,parts,expected in [('new',('old','different'),98),('same',('persisted','departed'),593)]:
        hit=x[key+'_correct']
        check(x[key+'_n']==expected==hit+sum(x.get(key+'_'+p,0) for p in parts)
              and 0<=x[key+'_multi']*2<=x[key+'_steps']
              and 0<=x.get(key+'_reached_then_left',0)<=x.get(key+'_misses_with_change',0)<=expected-hit,
              'Switch outcome')
    check(x['walks']==63 and x['new_steps']+x['same_steps']+x['tail']==x['changes']
          and x['new_correct']==a['subsets']['change']['floor']
          and x['new_correct']+x['same_correct']==a['scores']['floor_count'],'Changes and marks')


def main():
    src=version()
    out={}
    for mode in MODES:
        files=e.p.ready(mode)
        counts=Counter()
        for s in SITES:
            for i in range(e.p.count(s)):
                r=e.p.load(mode,s,i,files)
                counts.update(summarize(r['t'],r['base'][:,2],e.ev.truth(s,i)))
        check(e.p.ready(mode)==files,'Changed views')
        validate(counts,mode)
        print(mode,counts)
        out[mode]=counts
    check(src==version(),'Changed sources')
    save('switches',dict(source=src,results=out))


if __name__=='__main__':
    main()
