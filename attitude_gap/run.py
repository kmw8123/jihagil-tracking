"""Fit only on training chords. Finish all causal tracks before development scoring."""
from collections import Counter
from hashlib import sha256
import numpy as np
from threadpoolctl import threadpool_limits
from .data import (HERE,ROOT,YEARS,fingerprint,jobs,load,truth,verify_missing,save,digest)
from .model import basis,fit,seed,hidden,recover,old,check


def train(speed,source):
    h=sha256()
    stats,raw=Counter(),Counter()
    refs={k:[] for k in YEARS}
    xy=[]
    for job in jobs('train'):
        year,_,i=job
        d,step,a,s,c=load(job,h,speed,i==0)
        stats.update(c)
        if not len(a):
            raw.update(verify_missing(job))
        y,z=truth(job,s,h)
        x,b,pair=basis(d,step,y,z)
        xy.append((x,b))
        if pair is not None:
            refs[year].append((s[1:4].copy(),pair))
        stats.update(marks=len(y)-1,in_fit=int(len(b)>0),segments=len(b),starts=int(pair is not None))
        if not i:
            print('Training',year,flush=True)
    w=fit(xy)
    check((stats['walks'],stats['ticks'],stats['marks'])==(311,139021,4032),'Training coverage')
    check(stats['empty']==raw['checked']==4,'Empty records')
    doc=dict(source=source,train_inputs=h.hexdigest(),counts=stats,missing=raw,
             coefs=np.c_[w.real,w.imag].tolist())
    check(source==fingerprint(),'Code changed during train')
    save('model.json',doc)
    print('Training done',stats,w,flush=True)
    return refs,w


def generate(d,step,a,s,w,initial,control=False):
    t=d['t']
    keep=~hidden(a[:,0]-s[0])
    check(len(keep)==len(a),'Mask')
    empty=not len(a)
    cases={'natural':(a,d)} if empty else {
        'visible':(a,d), 'blind':(a[:0],d), 'periodic':(a[keep],d),
        'no_compass':(a[:0],dict(d,x=np.zeros_like(d['x'])))}
    ref,use=old(d,a)
    out={}
    for name,(rows,obs) in cases.items():
        hd,ok=recover(obs,rows,w,initial)
        check(all(np.allclose(abs(v),1.) for v in hd.values()),'Unit heading')
        if name in ('natural','visible'):
            np.testing.assert_allclose(hd['direct'],ref,rtol=0.,atol=1.e-8)
        if name in ('natural','blind','no_compass'):
            check(not ok.any(),'Hidden orientation leak')
        if control:
            n=len(t)//2
            first,active=recover({k:v[:n] for k,v in obs.items()},rows[rows[:,0]<=t[n-1]],w,initial)
            np.testing.assert_array_equal(active,ok[:n])
            for k,v in hd.items():
                np.testing.assert_allclose(v[:n],first[k],rtol=0,atol=1.e-7)
        direction=use & (step>=.2)
        if name=='periodic':
            direction &= hidden(t-s[0])&~ok
        angle={k:abs(np.angle(v[direction]*ref[direction].conj(),deg=True)) for k,v in hd.items()}
        out[name]=(dict((k,np.cumsum(step*v)) for k,v in hd.items()),angle,int(ok.sum()))
    return out


def freeze(speed,w,refs):
    stats,raw=Counter(),Counter()
    h=sha256()
    frozen={}
    for job in jobs('validation'):
        year,_,i=job
        d,step,a,s,c=load(job,h,speed,i==0)
        stats.update(c)
        if not len(a):
            raw.update(verify_missing(job))
        init,has=seed(s[1:4],refs[year])
        out=generate(d,step,a,s,w,init,not i or not len(a))
        for paths,angle,enabled in out.values():
            digest(h,*paths.values())
        stats.update(seed=int(has),seed_missing=int(has and not len(a)))
        frozen[job]=d['t'],s,out
        if not i:
            print('Frozen',year,flush=True)
    check((stats['walks'],stats['ticks'],stats['empty'])==(63,56533,1),'Validation coverage')
    return frozen,stats,raw,h.hexdigest()


def errors(t,paths,y,z):
    ix=t.searchsorted(y,side='right')-1
    check(ix[0]==-1 and np.all(np.diff(ix)>0) and np.all(y[1:]-t[ix[1:]]<=.501),'Timestamp alignment')
    output={}
    for k,p in paths.items():
        obs=np.r_[0j,p[ix[1:]]]
        err=abs(obs-z)
        vec=abs(np.diff(obs)-np.diff(z))
        output[k]=np.c_[err[1:],vec]
    return output


def group(rows):
    out=dict(walks=len(rows),ticks=sum(r[0] for r in rows),active=sum(r[1] for r in rows))
    mean=lambda x:round(float(x.mean()),5) if len(x) else None
    median=lambda x:round(float(np.median(x)),5) if len(x) else None
    base=np.vstack([r[2]['direct'] for r in rows])
    out['marks']=len(base)
    for k in rows[0][2]:
        loc,vec=np.vstack([r[2][k] for r in rows]).T
        theta=np.concatenate([r[3][k] for r in rows])
        num=lambda v:int(np.count_nonzero(v))
        before=base[:,0]<=5
        after=loc<=5
        out[k]=dict(pass3=num(loc<=3),pass5=num(after),gain=num(~before&after),loss=num(before&~after),
                    cumulative_mean=mean(loc),cumulative_median=median(loc),segment_mean=mean(vec),
                    segment_median=median(vec),segment3=num(vec<=3),segment5=num(vec<=5),
                    heading_n=len(theta),median_deg=median(theta),mean_deg=mean(theta))
    return out


def score(frozen):
    h=sha256()
    cases={}
    periodic=[]
    for job,(t,s,out) in frozen.items():
        y,z=truth(job,s,h)
        for name,(paths,angle,active) in out.items():
            delta=errors(t,paths,y,z)
            cases.setdefault(name,[]).append((job[0],len(t),active,delta,angle))
            if name=='periodic':
                pick=hidden(t[t.searchsorted(y[1:],side='right')-1]-s[0])
                if pick.any():
                    periodic.append((len(t),active,{k:v[pick] for k,v in delta.items()},angle))
    results={k:group([r[1:] for r in v]) for k,v in cases.items()}
    by_site={k:group([r[1:] for r in cases['blind'] if r[0]==k]) for k in YEARS}
    check(results['natural']['marks']==9 and all(results[k]['marks']==682 for k in
           ('blind','visible','periodic','no_compass')),'Lost markers')
    return dict(conditions=results,blind_by_site=by_site,during_masks=group(periodic),
                scoring_inputs=h.hexdigest())


def main():
    src=fingerprint()
    with np.load(ROOT/'models/ipin2025/speed.npz',allow_pickle=False) as f:
        speed=dict(f)
    refs,w=train(speed,src)
    h=sha256((HERE/'model.json').read_bytes()).hexdigest()
    frozen,c,r,sig=freeze(speed,w,refs)
    check(src==fingerprint() and h==sha256((HERE/'model.json').read_bytes()).hexdigest(),'Code changed')
    results=score(frozen)
    for k,v in results['conditions'].items():
        print(k,v['marks'],[(m,v[m]['pass5'],v[m]['segment_mean'],v[m]['median_deg'])
                             for m in ('direct','magnetic','learned')],flush=True)
    save('aggregate.json',dict(source={**src,'attitude_gap/model.json':h},counts=c,
                              missing=r,inputs_and_predictions=sig,**results))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
