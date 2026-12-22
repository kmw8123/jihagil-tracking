"""Choose a transported hypothesis without consulting detection times or labels."""
import numpy as np
from signal_sequence import control
from . import base as b,features as f


def expand(s,v,r):
    t=np.arange(len(s))
    k=t//2
    u=v.cumsum()
    z=r['z'][k]+(u-u[k*2])[:,None]
    ok=r['ok'][k]&(k*2>=b.before(s[:,2]))[:,None]
    return z,ok,np.where(ok,r['gain'][k],-2.),np.where(ok,r['score'][k],0.)


def choose(s,v,r):
    z,ok,gain,q=expand(s,v,r)
    n=len(s)
    i=np.arange(n)
    even=i%2==0
    m=len(f.LAGS)
    base=b.xy(s)
    u=v.cumsum()
    start=b.before(s[:,2])
    def proposal(section):
        subset=np.arange(2*m)[section]
        j=subset[gain[:,subset].argmax(1)]
        loc=z[i,j]
        gap=abs(loc-base)
        possible=ok[i,j]&(gap>=1.5)&(gap<=25.)&even
        strong=possible&(gain[i,j]>=.35)&(q[i,j]>=.60)
        loose=possible&(gain[i,j]>=.10)&(q[i,j]>=.40)
        t=(i-2).clip(0)
        agree=strong&(i-2>=start)&strong[t]&(abs(loc-loc[t]-(u-u[t]))<=4.)
        return loc,strong,loose,agree,j
    def follow(a,use):
        return control.follow(s,v,a,use,blend=.8,limit=14.,hold=6)
    goal,once,loose,accept,j=proposal(slice(None))
    x,_,_,screen,_=proposal(slice(0,m))
    y,_,_,match,_=proposal(slice(m,None))
    t=(i-20).clip(0)
    raw=base[t]+u-u[t]
    views=dict(baseline=s,conservative=follow(goal,accept),once=follow(goal,once),
               loose=follow(goal,loose),screen=follow(x,screen),match=follow(y,match),
               simple=follow(raw,even&(i-20>=start)))
    return views,dict(z=z,ok=ok,goal=goal,valid=ok[i,j],quality=q[i,j],gain=gain[i,j],
                      once=once,accept=accept,loose=loose,screen=screen,match=match,origin=j>=m)
