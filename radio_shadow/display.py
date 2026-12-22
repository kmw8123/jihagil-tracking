"""Causal display damping plus a retrospective timeliness check."""
from collections import Counter,defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from wall_field import reversal
from wall_field.diagnose import window
from . import streams as st,predict,guard,evaluate
b=st.b


def adapt(s,v):
    x=b.xy(s)
    out=s.copy()
    pos=x[0]
    for i in range(1,len(s)):
        if s[i,2]==s[i-1,2]:
            speed=v[i] if abs(v[i])>.1 else 0j
            err=x[i]-pos-speed
            mix=.35+.65*min(1.,max(0.,(abs(err)-1.5)/1.5))
            step=speed+mix*err
        else:
            step=x[i]-pos
        pos+=reversal.cap(step,1.5)
        out[i,:2]=pos.real,pos.imag
    return out


def choose(s,v,d):
    a=guard.evidence(s,v,d)
    use=guard.accept(a)
    joint=use['veto']&a['speed']
    views={'baseline':s}
    for name,mask in (('veto',use['veto']),('joint',joint)):
        views[name]=guard.policy.follow(s,v,a['goal'],mask,blend=.7,limit=8.,hold=4)
    combined=views['joint']
    smooth=guard.offset(s,combined)
    check=reversal.variants(combined,v)
    views.update(selective=check['selective'],lead=check['combined'],residual=smooth,
                 gentle=reversal.variants(smooth,v)['selective'],adapt=adapt(combined,v))
    masks={k:use['veto'] if k=='veto' else joint for k in views if k!='baseline'}
    return views,masks


def source():
    return guard.source()|st.code('DISPLAY.md','display.py','guard.json','../wall_field/reversal.py',
                                  '../wall_field/diagnose.py')


def read(w,d):
    return {k:w[k] for k in guard.KEYS}|{k:d[k] for k in ('tracks_point','tracks_value')}


def timing(w,views,y,counts):
    i,z=b.p.pm.clock(w,y)
    for name,s in views.items():
        p=b.xy(s)
        for t,q,f in zip(i,z,y[1:,3],strict=True):
            if s[t,2]!=f or abs(p[t]-q)<=5.:
                continue
            near=(abs(p-q)<=5.)&(s[:,2]==f)
            counts[name].update(total=1,truncated=int(t+10>=len(p)),**{window(near,t,10):1})


def main():
    src=source()
    files=predict.frozen()
    raw=st.ready()
    counts=defaultdict(Counter)
    def load(job):
        return read(st.get(job,raw),predict.get(job,files))
    data=evaluate.run(load,choose)
    for job in b.p.pm.jobs():
        w=st.get(job,raw)
        s,v=w['full'],w['full_v']
        views,_=choose(s,v,read(w,predict.get(job,files)))
        with np.load(b.p.pm.source(job),allow_pickle=False) as f:
            timing(w,views,f['POSI'],counts)
    for k,m in data['scores'].items():
        if counts[k]['total']!=m['wrong_xy_only']:
            raise ValueError('Different horizontal error count')
    if src!=source() or files!=predict.frozen() or raw!=st.ready():
        raise ValueError('Inputs changed')
    if data['scores']['veto']!=st.jsonfile(st.HERE/'guard.json')['scores']['veto']:
        raise ValueError('Different veto policy')
    st.dump(st.HERE/'display.json',dict(source=src,timing=counts,**data))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
