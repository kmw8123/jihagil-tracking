"""Mask only the measured inner core of paired tread marks and re-run."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from .geometry import v,motifs,layout
from ..branches.seeds import SEEDS
from ..branches.run import p,score,stats
from ..branches.model import locate

HERE=Path(__file__).parent
def init():
    global markers,config,drawings
    markers=motifs()
    config=v.setup()
    drawings=v.controls()

def one(job):
    s,f=job
    p.check(s=='2019','Split')
    w=p.src.view(s,f)
    t=w['t']
    raw=v.model.predict(w,*config)
    chart,_,_=v.drawing(*drawings,w['start'])
    marks,new,masks=layout(w['start'],drawings,markers,chart)
    changed=(new,*chart[1:])
    series={}
    zchart=({k:x.astype(float) for k,x in masks.items()},*chart[1:])
    counts=[]
    for seed in SEEDS:
        tracks=[]
        for j,d in enumerate((chart,changed)):
            x,_=locate(w,raw,d,[None]*len(t),{},seed=seed,alternative=False)
            tracks.append(x)
        different=np.any(~np.isclose(tracks[0],tracks[1],atol=1e-8,rtol=0,equal_nan=True),axis=1)
        walk=tracks[0]
        touches=0
        for k in marks:
            c=walk[walk[:,2]==k]
            touches+=int(np.sum(v.sm.wall(zchart,c[:,0]+1j*c[:,1],k)>0))
        counts.append([int(different.sum()),touches])
        series[seed]=tracks
    return t,series,np.sum(counts,axis=0)

def run():
    files=['PLAN.md','geometry.py','raster.py','../ink/treads.py','../ink/mask_check.py',
           '../branches/validate.py','../branches/validation.json','../branches/model.py']
    pins=lambda:{k:p.sha(HERE/k) for k in files}
    signature=pins()
    jobs=list(p.src.files(p.src.VAL))
    output=[];log=sha256()
    with ProcessPoolExecutor(max_workers=2,initializer=init) as pool:
        for r in pool.map(one,jobs):
            output.append(r)
            for pair in r[1].values():
                for a in pair:log.update(a.tobytes())
            print('replay',len(output),flush=True)
    p.check(signature==pins(),'Source drift')
    p.src.save_json(HERE/'raster_seal.json',dict(predictions=log.hexdigest(),source=signature,walks=len(output)))
    old=p.read(HERE.parent/'branches/validation.json')['scores']
    data=[(t,tracks,p.src.label(q[1])) for q,(t,tracks,_) in zip(jobs,output,strict=True)]
    result={}
    for seed in SEEDS:
        a,b=[[score(t,m[seed][i],y) for t,m,y in data] for i in (0,1)]
        p.check(stats(a)==old[str(seed)]['control'],'Different original')
        good=lambda r:(np.vstack(r)[:,1]>0)&(np.vstack(r)[:,0]<=5)
        m,n=good(a),good(b)
        result[str(seed)]=dict(control=stats(a),changed=stats(b),gained=int((~m&n).sum()),lost=int((m&~n).sum()))
    diff,touches=sum(row[2] for row in output)
    doc=dict(field_verified=False,validation=True,signature=p.sha(HERE/'raster_seal.json'),
       seed_ticks=sum(len(row[0]) for row in output)*len(SEEDS),different=int(diff),
       screen_in_motif=int(touches),results=result)
    p.src.save_json(HERE/'raster.json',doc)
    print('changes',diff,touches,[(r['control']['hit5'],r['changed']['hit5']) for r in result.values()])
if __name__=='__main__':run()
