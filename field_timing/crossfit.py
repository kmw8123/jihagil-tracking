"""Rebuild out-of-walk magnetic matches; pair scorers exclude the entire query site."""
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from stride_field.train import row,hashes,YEARS,train_fixes,split_indices,sessions
from stride_field.records import ROOT,manifest,get,pm,hashfile
from stride_field.signature import profile,pick,stack,query,TOP

HERE=Path(__file__).resolve().parent
OUT=ROOT/'field-timing'
KINDS={'route':split_indices,'session':sessions}
HISTORY=40


def signature():
    return dict(hashes(),crossfit=hashfile(Path(__file__)))


def file(year,i,kind):
    if year not in YEARS or i<0 or kind not in KINDS:
        raise ValueError('Only training walks')
    return OUT/f'{year}-{kind}-{i}.npz'


def surveys(year,sig):
    markers=list(train_fixes(year))
    rows=[row(get((year,'train',i),sig),y) for i,y in enumerate(markers)]
    return markers,rows


def train_pairs(year,sig):
    markers,rows=surveys(year,sig)
    parts=[]
    for _,ref,held in split_indices(markers):
        bank=stack([rows[j][0] for j in ref])
        x=stack([rows[j][1] for j in held])
        label=np.concatenate([rows[j][2] for j in held])
        z,ok,a=query(x,bank)
        parts.append((a[ok],np.exp(-.5*(abs(label[:,None]-z)/3.)**2)[ok]))
    return tuple(np.concatenate(q) for q in zip(*parts))


def fit_other(pairs,year):
    x,y=(np.concatenate([pairs[j][k] for j in YEARS if j!=year]) for k in (0,1))
    return HistGradientBoostingRegressor(max_iter=75,learning_rate=.085,max_leaf_nodes=15,
        min_samples_leaf=55,l2_regularization=3.,early_stopping=False,random_state=42831).fit(x,y)


def query_walk(d,y):
    # Only the frame selection for computing losses uses the training marker clock.
    # For any supervised frame keep every required earlier update (at 1s offsets).
    t=d['t']
    i=t.searchsorted(y[1:,0],side='right')-1
    i=i[(i>=0)&(y[1:,0]-t[i]<=.501)]
    level=d['prior'][:,2]
    q=profile(d['active'],level,d['mag'],d['valid'])
    j=np.unique((i[:,None]-np.arange(0,HISTORY+1,2)).clip(0))
    return j,pick(q,j)


def build(year,sig,reg):
    markers,rows=surveys(year,sig)
    inputs=[query_walk(get((year,'train',i),sig),y) for i,y in enumerate(markers)]
    digest={}
    for kind,split in KINDS.items():
        seen=set()
        for _,ref,held in split(markers):
            if set(ref)&set(held) or set(held)&seen or len(ref)+len(held)!=len(rows):
                raise ValueError('Fold overlap')
            seen.update(held)
            bank=stack([rows[j][0] for j in ref])
            q=stack([inputs[j][1] for j in held])
            n=len(q['ready'])
            z=np.zeros((n,TOP),complex)
            r=np.zeros(z.shape,'f4')
            indices=np.flatnonzero(q['ready'])
            for offset in range(0,len(indices),256):
                ii=indices[offset:offset+256]
                points,ok,x=query(pick(q,ii),bank)
                z[ii]=points
                if ok.any():
                    a=np.zeros_like(points.real,'f4')
                    a[ok]=reg.predict(x[ok]).clip(0,1)
                    r[ii]=a
            lo=0
            for j in held:
                ticks=inputs[j][0]
                end=lo+len(ticks)
                f=file(year,j,kind)
                np.savez(f,ticks=ticks,z=z[lo:end],route=r[lo:end])
                digest[f.name]=hashfile(f)
                lo=end
            if lo!=n:
                raise ValueError('Lost observations')
        if len(seen)!=len(markers):
            raise ValueError('Incomplete training partition')
        print(year,kind,'ready',flush=True)
    return digest


def main():
    OUT.mkdir(exist_ok=True)
    sig=manifest()
    log=dict(source=signature(),pairs={},files={})
    pairs={}
    for year in YEARS:
        pairs[year]=train_pairs(year,sig)
        log['pairs'][year]=len(pairs[year][1])
        print(year,log['pairs'][year],flush=True)
    if sum(log['pairs'].values())!=55616:
        raise ValueError('Unexpected training scenarios')
    for year in YEARS:
        log['files'].update(build(year,sig,fit_other(pairs,year)))
    if signature()!=log['source'] or len(log['files'])!=622:
        raise ValueError('Changed source or partial run')
    (OUT/'crossfit.json').write_text(json.dumps(log,indent=2),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
