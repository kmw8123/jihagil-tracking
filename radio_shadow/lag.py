"""Post-replay error geometry, never called from a predictor."""
from collections import Counter,defaultdict
import numpy as np
from . import predict,policy,streams as st
b=st.b


def direction(truth,base):
    delta=np.diff(truth)
    unit=delta/abs(delta).clip(1.e-6)
    err=(base-truth[1:])*unit.conj()
    return np.where(abs(delta)<5.,'short',np.where(abs(err.imag)>abs(err.real),
                     'side',np.where(err.real<0,'behind','ahead')))


def main():
    files=st.ready()
    scored=predict.frozen()
    stats=defaultdict(Counter)
    for job in b.p.pm.jobs():
        w=st.get(job,files)
        d=predict.get(job,scored)
        s=w['full']
        v=w['full_v']
        x=b.xy(s)
        u=v.cumsum()
        views,masks=policy.choose(s,v,d)
        with np.load(b.p.pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        i,z=b.p.pm.clock(w,y)
        axes=direction(b.xy(b.meters(y,w['origin'])),x[i])
        hit=abs(x[i]-z)<=5.
        change=y[:-1,3]!=y[1:,3]
        for j in np.flatnonzero((s[i,2]==y[1:,3])&~hit):
            e=z[j]
            t=i[j]
            hist=np.arange(max(0,t-10),t)
            after=np.arange(t+1,min(t+11,len(v)))
            near=(abs(x-e)<=5.)&(s[:,2]==y[j+1,3])
            past=near[hist].any()
            future=near[after].any()
            window='both' if past and future else 'past' if past else 'future' if future else 'neither'
            c=Counter(n=1,change=int(change[j]),truncated=int(len(after)<10),**{window:1})
            for name in ('tracks','points','motion','distance'):
                c[name+'_gain']=int(abs(complex(*views[name][t,:2])-e)<=5.)
                c[name+'_recent']=int(masks[name][max(0,t-9):t+1].any())
            for name,vector in (('imu',u),('screen',x)):
                for seconds in (1,2,3):
                    k=max(t-2*seconds,0)
                    last=vector[t]-vector[k]
                    p=x[t]+last
                    c[name+str(seconds)]=int(abs(p-e)<=5.)
            stats[str(axes[j])].update(c)
            stats['all'].update(c)
    if stats['all']['n']!=33 or files!=st.ready() or scored!=predict.frozen():
        raise ValueError('Incomplete analysis')
    report=dict(source=predict.source()|st.code('lag.py','metrics.json'),counts=stats)
    st.dump(st.HERE/'lag.json',report)
    for k,q in stats.items():
        print(k,q['n'],q['future'],q['neither'],q['tracks_gain'],q['imu2'],q['screen2'])


if __name__=='__main__':
    main()
