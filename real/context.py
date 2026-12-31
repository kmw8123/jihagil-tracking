"""Causal geometry and signal compatibility. The selected rows never alter feature values."""
import numpy as np
from .kinematic import diff,sm

def proj(a,b):return (a*b.conjugate()).real/np.maximum(.25,abs(b))
def ratio(a,b):return (a*b.conjugate()).real/np.maximum(.25,abs(a)*abs(b))

def features(a,z,names,query=None):
    n,m=z.shape
    t=a['t'];j=np.arange(n) if query is None else np.asarray(query)
    x=np.empty((len(j),m,126),'f')
    count=0;labels=[]
    def col(key,v):
        nonlocal count
        v=np.asarray(v)
        if v.ndim==1:v=v[:,None]
        x[:,:,count]=v
        labels.append(key);count+=1
    def rel(key,e):
        col(key,e);col(key+'_diff',e-e[:,:1])
    p=a['p'];raw=a['raw'];ix=a['index'];fix=a['z'];acc=a['acc']
    length=np.cumsum(abs(diff(p)));u=j-np.minimum(j,16)
    h=p[j]-p[u];loc=z[j];base=loc[:,:1];change=loc-base
    col('elapsed',np.log1p(t[j]));col('walk',np.log1p(length[j]))
    col('speed',sm(abs(diff(p)),.15)[j]);col('delay',a['delay'][j])
    col('dir_stability',abs(h)/(length[j]-length[u]+.15))
    col('turn',sm(abs(a['spin']),.14)[j])
    col('drift',abs(p[j]-raw[j]))
    col('gyro',a['gyro'][j])
    for slope in [.14,.012]:
        col(f'compass_{slope}',abs(sm(a['phase'],slope)[j]))
        col(f'halt_{slope}',sm(a['context'][:,3],slope)[j])
        col(f'speedCV_{slope}',sm(abs(a['cnn']-a['mlp']),slope)[j])
        col(f'spin_{slope}',sm(abs(a['spin']),slope)[j])
    col('start_offset',abs(loc));col('correction',abs(change))
    col('forward',proj(change,h[:,None]));col('side',abs(proj(change,1j*h[:,None])))
    col('radial',proj(change,p[j,None]))
    col('centroid',abs(loc-loc.mean(1,keepdims=True)))
    col('rms_radius',np.mean(abs(loc-loc.mean(1,keepdims=True)),axis=1))
    col('agreement',np.mean(abs(loc-base)<5.,axis=1))
    for anchor in ['raw','pdr','stage6','gyro_long','gyro_short','align_dynamic','filter1','filter5','receiver_slow','receiver_fast','course_stream']:
        unit=z[:,names.index(anchor)]
        col('near_'+anchor,abs(loc-unit[j,None]))
    for win in [6,22,72,180]:
        k=np.maximum(0,j-win)
        v=loc-z[k];w=(p[j]-p[k])[:,None]
        size=(length[j]-length[k])[:,None]
        col(f'progress{win}',abs(v)/(size+.35))
        col(f'angle{win}',ratio(v,w))
        rel(f'disagree{win}',abs(v-w))
        col(f'forward{win}',proj(change,w))
        col(f'turn{win}',abs(w)/(size+.15))
        col(f'heading{win}',abs(v-(raw[j]-raw[k])[:,None]))
    # All following windows stop at the most recent accepted location.
    at=np.r_[0,ix];y=np.r_[0j,fix];u=np.searchsorted(at,j,side='right')-1
    time=t[at];age=t[j]-time[u]
    sigma=np.r_[0.,acc];diff0=z[at]-y[:,None]
    err=np.diff(diff0,axis=0,prepend=diff0[:1])
    col('radio_n',np.log1p(u));col('age',age)
    col('reported',sigma[u]);col('receiver_residual',abs(diff0[u]))
    col('receiver_speed',sm(abs(diff(y))/np.maximum(.1,np.diff(time,prepend=0.)),.12)[u])
    col('availability',u/(t[j]+1.))
    col('receiver_delta',abs(loc-y[u,None]))
    col('rx_anchor',abs(loc-p[j,None]-y[u,None]+p[at[u],None]))
    col('radio_angle',proj(change,y[u,None]-base))
    for k in [.26,.045]:
        r=sm(diff0,k)
        rel(f'shift{k}',abs(r[u]))
        col(f'signed{k}',proj(change,r[u]))
        rel(f'residual{k}',sm(np.minimum(abs(diff0),80.),k)[u])
        col(f'increment{k}',sm(np.minimum(abs(err),40.),k)[u])
        col(f'noise{k}',sm(np.minimum(abs(diff0-r),40.),k)[u])
        col(f'scale{k}',sm(sigma,k)[u])
    for lag in [3.,15.,45.]:
        prev=np.searchsorted(time,time-lag,side='right').clip(min=1)-1
        dx=(y-y[prev])[:,None];dp=z[at]-z[at[prev]];ce=abs(dx-dp)
        rel(f'radio{lag}',sm(np.minimum(ce,80.),.13)[u])
        col(f'radio_fit{lag}',sm(ratio(dp,dx),.18)[u])
        col(f'abs_rx{lag}',sm(abs(dx),.18)[u])
    for delay in [.06,.19]:
        delayed=sm(z,delay)[at]-y[:,None]
        rel(f'slow_fit_{delay}',sm(np.minimum(80.,abs(delayed)),.12)[u])
    out=np.ascontiguousarray(x[:,:,:count])
    if not np.isfinite(out).all():raise ValueError('invalid feature')
    return out,labels
