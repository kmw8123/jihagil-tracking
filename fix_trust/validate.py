"""Re-run map, heading, and position correction after causal GPS screening."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from signal_match.baseline import (tasks,inputs,variants,vector,stable,correct,xy_options,feats,
                                  fuse,infer,weights,record,atlas,locate,path)
from motion_bank.validate import (mode,grade,success,collect,cache,source,replay)
from motion_bank.steady import assets,post,movement
from motion_bank.compare import pair
from .train import (HERE,ROOT,YEARS,VAL,load,PRIVATE,save,labels,fixes,verify,checksum,signature)
from .model import predict,LIMIT


def dest(job):
    yr,part,i=job
    if part!='validation' or yr not in VAL or i<0 or i>=VAL[yr]:raise ValueError(job)
    cache(*job)
    return PRIVATE.parent/'fix_trust01'/yr/f'validation-{i:03}.npz'


def filtered(job,support):
    g,links,o,base,start,a=inputs(job)
    direct=variants(o,base,a)[0]['direct']
    v=vector(direct)
    field=atlas(job[0])
    ref=load(path(job))
    x,j,s=fixes(job,ref)
    np.testing.assert_allclose(x,base['gps'],rtol=0.,atol=1e-7)
    np.testing.assert_array_equal(v,ref['v'])
    gps,i,est=predict(base['t'],x,v,base['ref'],base['floor'],assets(job[0])[0],
                      load(HERE/'trust.npz'))
    d=dict(base,gps=gps)
    def track(f):
        c,e=[dict(q,floor=f,gps=gps) for q in (d,direct)]
        p,q=[locate(z,g,links,start[3],atlas=field,**xy_options())[0] for z in (c,e)]
        return fuse(p,q,infer(feats(p,q,c,e,g),weights()))
    plain=track(d['floor'])
    prev=plain
    if support is not None:
        initial=record(job)[2]['floor']
        if not np.array_equal(initial,d['floor']):prev=track(initial)
        prev=correct(prev,d,o,g,support)
    out={k:ref[k] for k in ('t','ref','start','origin','v','pressure')}
    for k,q in [('plain',plain),('prior',prev)]:
        out[k]=stable(q,d['t'],start[0],d['ref'],v)
        np.testing.assert_array_equal(ref[k][:,2],out[k][:,2])
        if not len(i):np.testing.assert_array_equal(ref[k],out[k])
    save(dest(job),**out)
    return out,(x,j,s,i,est)


def track(d,key,data,index,m):
    a=mode(d,key)
    p=data[key+'_prob']
    r,z,_=replay(a,data[key+'_pts'],p,index,m)
    final=post(a,z,r['cluster'],p,key=='combined')['control']
    return a['prior'],final


def run(task):
    job,support=task
    f,meta=filtered(job,support)
    normal=load(path(job))
    denied=load(cache(*job,kind='modes'))
    index,m=assets(job[0])
    data=load(cache(*job))
    out={}
    for k in ('field','combined'):
        states={}
        for tag,d in [('normal',normal),('off',denied),('learned',f)]:
            states[tag+'_base'],states[tag]=track(d,k,data,index,m)
        states['prior']=states.pop('normal')
        out[k]=grade(job,f,states),{k:movement(v,f) for k,v in states.items()}
    x,j,s,i,est=meta
    with np.load(source(job),allow_pickle=False) as src:y=src['POSI']
    valid,err,w=labels(f,y,x,j,s,i)
    q=np.c_[err,w,x[i[valid],2],est[valid]]
    return job[0],out,q,len(i),int((est>LIMIT).sum())


def summary(rows):
    ans={}
    for yr in ('all',*YEARS):
        group=[r for r in rows if yr in ('all',r[0])]
        err,w,rad,est=np.vstack([r[2] for r in group]).T
        def avg(x):
            return round(float(np.average(x,weights=w)),4) if len(w) else None
        r=dict(eligible=sum(z[3] for z in group),rejected=sum(z[4] for z in group),pairs=len(err),
               references=round(w.sum()),radius_mae=avg(abs(err-rad)),
               model_mae=avg(abs(err-est)),radius_log_mae=avg(abs(np.log1p(err)-np.log1p(rad))),
               model_log_mae=avg(abs(np.log1p(err)-np.log1p(est))),
               gate=dict(pass_small=int(((err<=LIMIT)&(est<=LIMIT)).sum()),
                         pass_large=int(((err>LIMIT)&(est<=LIMIT)).sum()),
                         reject_small=int(((err<=LIMIT)&(est>LIMIT)).sum()),
                         reject_large=int(((err>LIMIT)&(est>LIMIT)).sum())))
        ans[yr]=r
    return ans


def package(rows,key):
    records=[r[1][key][0] for r in rows]
    scores=collect(records)
    for name,old in [('prior','normal'),('off','denied')]:
        ref=json.loads((ROOT/f'motion_bank/steady_{old}_{key}.json').read_text('utf8'))
        for yr in ('all',*YEARS):
            for field in ('pass5','pass3','floor_count','missing','median_m','p90_m'):
                assert ref['scores'][yr]['all']['control'][field]==scores[yr]['all'][name][field]
    out={}
    for k in records[0][2]:
        steps,total,sensor,cap,jumps=sum(r[1][key][1][k] for r in rows)
        out[k]=dict(distance_ratio=round(float(total/sensor),4),
                    cap_pct=round(100*float(cap/steps),2),jumps=int(jumps))
    s={k:np.concatenate([success(z[2][k]) for z in records]) for k in records[0][2]}
    paired={k:pair(s[k],s['learned']) for k in ('prior','off')}
    paired['base']=pair(s['normal_base'],s['learned_base'])
    return dict(scores={y:r['all'] for y,r in scores.items()},motion=out,paired=paired)


def lock():
    return {f:checksum(ROOT/f) for f in ('fix_trust/training.json','fix_trust/train_lock.json',
            'fix_trust/trust.npz','fix_trust/validate.py','motion_bank/steady_lock.json',
            'motion_bank/validate.py','corridor_axis/soft.py','signal_match/baseline.py')}


def main():
    verify(HERE/'train_lock.json',signature())
    verify(HERE/'validation_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for i,z in enumerate(pool.map(run,tasks())):
            rows.append(z)
            if i%10==0:print('replayed',i+1,flush=True)
    result={'quality':summary(rows)}
    print(result['quality']['all'],flush=True)
    for key in ('field','combined'):
        r=package(rows,key)
        result[key]=r
        print(key,[(k,x['pass5'],x['pass3'],x['p90_m']) for k,x in r['scores']['all'].items()])
    verify(HERE/'validation.json',result)


if __name__=='__main__':main()
