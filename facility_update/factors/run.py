"""Validation factorial study. Predictions are made without scoring data."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..branches import validate as v
from ..branches.run import p,score,stats
from ..branches.seeds import SEEDS
from .model import locate

HERE=Path(__file__).parent
CONDS={str(i)+str(a)+str(r):dict(ink=bool(i),axis=bool(a),redraw=bool(r))
       for i in (0,1) for a in (0,1) for r in (0,1)}
CONDS.update(vector=dict(aligned=True,axis=False),
             vector_free=dict(aligned=True,axis=False,ink=False,redraw=False))
PINS=['run.py','model.py','PLAN.md','../branches/validation.json','../branches/val_seal.json',
      '../branches/validate.py','../../unseen_site/static_map.py','../../unseen_site/metrics.py']

def references(w,raw,d):
    out=raw.copy()
    az=None;pt=prev=0j;level=w['start'][3]
    for i,row in enumerate(raw):
        if not np.isfinite(row).all():continue
        if row[2] in d[0]:level=row[2]
        z=complex(*row[:2])
        if abs(w['phase'][i])>.05:az=np.angle(w['phase'][i])+w['phi'][i]-.5*w['turn'][i]
        if az is not None:
            pt+=min(1.5,abs(z-prev))*np.exp(1j*az)
            out[i]=(pt.real,pt.imag,level)
        else:out[i]=np.nan
        prev=z
    floor=raw.copy();floor[:,2]=out[:,2]
    return dict(raw=raw,floor_only=floor,phase_only=out)

def replay(w,raw,m,seed,opts):
    notes=[]
    x,e=locate(w,raw,m,[None]*len(raw),{},seed=seed,checkpoints=notes,**opts)
    p.check(not e.any(),'No inventory')
    if seed==SEEDS[0]:
        n=min(128,len(raw)//2)
        cut={k:(q if k=='start' or q.ndim==0 else q[:n+int(k=='p')]) for k,q in w.items()}
        short,_=locate(cut,raw[:n],m,[None]*n,{},seed=seed,**opts)
        np.testing.assert_array_equal(x[:n],short)
    return x,np.array([len(notes),sum(e[1]<384 for e in notes),sum(e[2]>1.5 for e in notes)],int)

def init():
    global controls,network
    controls=v.controls()
    network=v.setup()

def worker(args):
    s,f=args
    p.check(s=='2019','Split')
    w=p.src.view(s,f)
    m,_,_=v.drawing(*controls,w['start'])
    raw=v.model.predict(w,*network)
    refs=references(w,raw,m)
    runs={}
    for name,opts in CONDS.items():
        for seed in SEEDS:
            runs[name,seed]=replay(w,raw,m,seed,opts)
    return w['t'],refs,runs

def compare(batch,base):
    success=lambda a:(a[:,1]==1)&(a[:,0]<=5)
    x,y=[np.vstack([success(a).sum() for a in rows]) for rows in (batch,base)]
    p1,p2=[success(np.vstack(rows)) for rows in (batch,base)]
    return dict(**stats(batch),up=int((x>y).sum()),down=int((x<y).sum()),
                gained=int(sum(p1&~p2)),lost=int(sum(p2&~p1)))

def grade(jobs,outputs):
    old=p.read(HERE.parent/'branches/validation.json')
    data=[(*q,p.src.label(f)) for (_,f),q in zip(jobs,outputs,strict=True)]
    baseline=[score(t,r['raw'],y) for t,r,_,y in data]
    p.check(stats(baseline)==old['no_plan'],'Reproduce velocity validation')
    refs={k:stats([score(t,r[k],y) for t,r,_,y in data]) for k in data[0][1]}
    table={}
    for name in CONDS:
        byseed={}
        for seed in SEEDS:
            series=[score(t,runs[name,seed][0],y) for t,_,runs,y in data]
            if name=='111':
                p.check(stats(series)==old['scores'][str(seed)]['control'],'Reproduce frozen map')
            ref=[score(t,runs['111',seed][0],y) for t,_,runs,y in data]
            counts=sum(runs[name,seed][1] for _,_,runs,_ in data)
            byseed[str(seed)]={**compare(series,ref),'ticks':int(counts[0]),
                               'low_ess':int(counts[1]),'limited':int(counts[2])}
        table[name]=byseed
    return refs,table

def run():
    pins={f:p.sha(HERE/f) for f in PINS}
    for f,h in p.read(HERE.parent/'branches/val_seal.json')['source'].items():
        p.check(h==p.sha(HERE.parent/'branches'/f),'Source drift')
    jobs=list(p.src.files(p.src.VAL))
    outputs=[];check=sha256()
    with ProcessPoolExecutor(max_workers=2,initializer=init) as pool:
        for result in pool.map(worker,jobs):
            outputs.append(result)
            t,refs,runs=result
            check.update(t.tobytes())
            for r in refs.values():check.update(r.tobytes())
            for x,n in runs.values():check.update(x.tobytes())
            print('CNR',len(outputs),flush=True)
    p.check(pins=={f:p.sha(HERE/f) for f in PINS},'Input changed')
    p.src.save_json(HERE/'sealed.json',dict(source=pins,digest=check.hexdigest(),
        validation=p.src.VAL,walks=len(outputs),prefixes=len(outputs)*len(CONDS),conditions=CONDS))
    refs,table=grade(jobs,outputs)
    doc=dict(validation=True,field_verified=False,reference=refs,metrics=table,
             signature=p.sha(HERE/'sealed.json'))
    p.src.save_json(HERE/'result.json',doc)
    print('velocity, floor, phase', [x['hit5'] for x in refs.values()])
    for k,r in table.items():print(k,[v['hit5'] for v in r.values()])

if __name__=='__main__':run()
