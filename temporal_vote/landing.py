"""Limit horizontal re-anchoring when the floor matcher has just restarted."""
import json
import numpy as np
from route_transfer.online import cap
from . import combine,check,read,save,stamp,digest,LOCAL

ARMS=('previous','features','combined','smooth','protected','cautious','guarded')


def version():
    return combine.version()|stamp('joint-freeze.json combined.json LANDING.md landing.py')


def protect(original,updated):
    check(len(original)>0 and updated.shape==original.shape==(len(original),3)
          and np.array_equal(original[:,2],updated[:,2],equal_nan=True)
          and np.array_equal(np.isfinite(original),np.isfinite(updated)),'Unpaired displays')
    out=original.copy()
    previous=None
    last=None
    age=24
    for i,r in enumerate(original):
        if not np.isfinite(r).all():
            age=0
            continue
        if last is not None and (last!=i-1 or r[2]!=original[last,2]):
            age=0
        b=complex(*r[:2])
        here=complex(*updated[i,:2])
        fraction=max(0.,min(1.,(age-12)/12.))
        goal=(1.-fraction)*b+fraction*here
        if previous is None:
            previous=b
        else:
            previous+=cap(goal-previous,1.5*(i-last))
        out[i,:2]=previous.real,previous.imag
        last=i
        age+=1
    return out


def generate():
    src=version()
    idx={}
    site=combine.study.site
    sig=site.ready()
    _,models=combine.infer.train.ready()
    kernel=combine.fit.load()['time']
    building=None
    for s,i,d,paths in combine.frozen():
        if building!=s:
            atlas=combine.infer.field.build(site.training(s,sig))
            building=s
        w=site.load(s,site.codes(s,'validation')[i],sig)
        check(not {'mark','z','POSI'}&set(w),'Unlabeled replay')
        np.testing.assert_array_equal(d['t'],w['t'])
        b=paths['features']
        t=len(b)//2
        grid=combine.grid(w,w['v'],b[:,2],atlas,models)
        x=dict(base=b,v=w['v'],reference=b[:,2],**grid)
        def compute(x,primary=False):
            raw=combine.controller.choose(x,{'time':kernel})['time']
            if primary:
                np.testing.assert_allclose(combine.controller.apply(x,raw),paths['combined'],
                                           atol=1.e-7,rtol=0.,equal_nan=True)
            return combine.controller.apply(x,raw,True)
        cautious=compute(x,True)
        np.testing.assert_allclose(cautious[:t],compute(combine.field.stream(x,t)),
                                   atol=1.e-7,rtol=0.,equal_nan=True)
        paths['cautious']=cautious
        selected={'cautious':cautious}
        for name,method in [('smooth','features'),('protected','combined'),('guarded','cautious')]:
            b=d['base']
            q=paths[method]
            out=protect(b,q)
            n=len(b)//2
            np.testing.assert_array_equal(out[:n],protect(b[:n],q[:n]))
            selected[name]=out
        f=LOCAL/f'landing-{s}-{i}.npz'
        if f.exists():
            with np.load(f,allow_pickle=False) as prev:
                for k,v in selected.items():
                    np.testing.assert_array_equal(prev[k],v)
        else:
            with f.open('xb') as fd:
                np.savez(fd,**selected)
        idx[f.name]=digest(f)
    check(len(idx)==9 and version()==src,'Changed landing')
    f=LOCAL/'landing.json'
    if f.exists():
        check(json.loads(f.read_text('utf8'))==idx,'Changed landing index')
    else:
        f.write_text(json.dumps(idx,sort_keys=True),'utf8')
    save('landing-freeze',dict(source=src,index=digest(f),walks=len(idx)))


def frozen():
    d=read('landing-freeze')
    f=LOCAL/'landing.json'
    check(d['source']==version() and digest(f)==d['index'],'Landing predictions')
    idx=json.loads(f.read_text('utf8'))
    for s,i,data,views in combine.frozen():
        f=LOCAL/f'landing-{s}-{i}.npz'
        check(digest(f)==idx[f.name],'Trajectory changed')
        with np.load(f,allow_pickle=False) as extra:
            paths={k:views[k] for k in ARMS[:3]}|dict(extra)
            check(set(paths)==set(ARMS),'Arms')
            yield s,i,data,paths


def evaluate():
    from corridor_posterior import evaluate as ev
    src=version()|stamp('landing-freeze.json ../corridor_posterior/evaluate.py '
        '../route_transfer/evaluate.py ../yaw_anchor/evaluate.py ../tracking/evaluate.py')
    r=ev.compare(frozen())
    old=read('combined')['result']
    for key in ARMS[:3]:
        for g,rows in r['groups'].items():
            check(rows[key]==old['groups'][g][key],'Control change')
    ev.report('external',r)
    print('first',[(k,d['change5']) for k,d in r['groups']['all'].items()])
    save('landing',dict(source=src,result=r))


if __name__=='__main__':
    generate()
    evaluate()
