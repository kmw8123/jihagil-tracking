"""Materialize only the five established development schedules; no scoring marks."""
import json
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import fit,sensors,fixes,pose,check,read,save,stamp,digest,LOCAL,SITES

ROOT=LOCAL/'tracks'


def version():
    return fixes.version()|stamp('fixes.json pose.py freeze.py FILTER.md')


def file(job):
    check(job[1]=='validation','No alternate split')
    return ROOT/sensors.file(job).name


def narrow(w,n):
    return {k:w[k] for k in ('begin','level')}|{k:w[k][:n] for k in ('v','f','gps','error','valid')}


def predict(w,atlas,a,b,n):
    def clip(d):
        return {k:x[:n] for k,x in d.items()}
    return pose.replay(narrow(w,n),atlas,clip(a),clip(b))


def main():
    src=version()
    ROOT.mkdir(exist_ok=True,parents=True)
    check(not ROOT.is_symlink(),'External cache')
    data=sensors.ready()
    keys=fit.p.ready()
    idx=fixes.ready()
    stats={}
    files={}
    for s in SITES:
        train=fit.p.train(s,keys)
        atlas=pose.geometry(train)
        count=Counter()
        for job in sensors.jobs('validation'):
            if job[0]!=s:
                continue
            w=sensors.load(job,data)
            a=fixes.load(job,'full',idx)
            b=fixes.load(job,'sparse',idx)
            n=len(w['t'])
            out=predict(w,atlas,a,b,n)
            hold=n//2
            sample=predict(w,atlas,a,b,hold)
            values={}
            for name,track in out.items():
                for k,x in track.items():
                    check(x.shape==(n,) and np.isfinite(x).all(),'Non-finite')
                    np.testing.assert_allclose(sample[name][k],x[:hold],atol=1.e-8,rtol=0.)
                    values[name+'_'+k]=x
                check(np.max(abs(np.diff(np.r_[w['begin'],track['capped']])))<=1.50001,'Speed')
            f=file(job)
            if f.exists():
                with np.load(f,allow_pickle=False) as old:
                    check(set(old.files)==set(values),'Changed scenario')
                    for k,x in values.items():
                        np.testing.assert_array_equal(old[k],x)
            else:
                np.savez_compressed(f,**values)
            files[f.name]=digest(f)
            count.update(walks=1,ticks=n,cuts=1,natural=int(w['natural']),views=5)
        stats[s]=count
        print(s,dict(count),flush=True)
    f=ROOT/'manifest.json'
    if f.exists():
        check(json.loads(f.read_text('utf8'))==files,'Changed cache')
    else:
        f.write_text(json.dumps(files,sort_keys=True),'utf8')
    check(version()==src and len(files)==63,'Changed source')
    save('freeze',dict(source=src,sites=stats,total=sum(stats.values(),Counter()),index=digest(f)))


def all_paths():
    d=read('freeze')
    f=ROOT/'manifest.json'
    check(d['source']==version() and d['index']==digest(f),'Wrong replay')
    data=sensors.ready()
    keys=json.loads(f.read_text('utf8'))
    rows={}
    for job in sensors.jobs('validation'):
        q=file(job)
        check(digest(q)==keys[q.name],'Changed paths')
        with np.load(q,allow_pickle=False) as a:
            rows[job[0],job[2]]=sensors.load(job,data),dict(a)
    check(len(rows)==63,'Missing query')
    return rows


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
