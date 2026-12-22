"""Cross-fit training retrieval and record unlabeled queries in local storage only."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from signal_sequence import prepare as p,train,predict,history as h
from . import align,samples

HERE=Path(__file__).resolve().parent
OUT=p.ROOT/'sequence-match'
SPLITS=('route','session')
MODES=('full','sparse','none')


def version():
    return dict(input=p.version(),**{k:p.hashfile(HERE/(k+'.py')) for k in ('samples','align','collect')},
        history=p.hashfile(Path(h.__file__)),splits=p.hashfile(Path(train.__file__)))


def file(job,mode):
    p.path(job)
    if mode not in (SPLITS if job[1]=='train' else MODES):
        raise ValueError('Mask does not fit job')
    return OUT/f'{job[0]}-{job[1]}-{job[2]}-{mode}.npz'


def save(job,m,r,files):
    path=file(job,m)
    np.savez(path,**r)
    files[path.name]=p.hashfile(path)


def one(yr):
    files=p.ready()
    ctrl=p.c.load('control')['files']
    rows=p.train(yr,files)
    markers=[w['mark'] for w in rows]
    output={}
    for name,split in zip(SPLITS,(train.split_indices,train.sessions),strict=True):
        seen=set()
        for _,ref,query in split(markers):
            if set(ref)&set(query) or seen&set(query) or set(ref)|set(query)!=set(range(len(rows))):
                raise ValueError('Split overlap')
            keys,banks=align.build(rows,ref)
            for i in query:
                w=rows[i]
                q=samples.sequence(w,w['v'],w['f'],keys,'full')
                r=align.search(q,banks)
                save((yr,'train',i),name,r,output)
                seen.add(i)
        if len(seen)!=len(rows):
            raise ValueError('Missing training query')
        print(yr,name,len(seen),flush=True)
    keys,banks=align.build(rows,np.arange(len(rows)))
    checks=0
    for job in p.pm.jobs():
        if job[0]!=yr:
            continue
        w=p.load(job,files)
        d=p.c.inputs(job,ctrl)
        np.testing.assert_array_equal(d['fast'][:,2],d['full'][:,2])
        np.testing.assert_array_equal(w['v'][p.c.MODES.index('fast')],w['v'][p.c.MODES.index('full')])
        for mode in MODES:
            f=d[mode][:,2]
            v=w['v'][p.c.MODES.index(mode)]
            q=samples.sequence(w,v,f,keys,mode)
            r=align.search(q,banks)
            n=min(len(v)//2,113)
            short=samples.sequence(predict.truncate(w,n),v[:n],f[:n],keys,mode)
            check=align.search(short,banks)
            for k,y in check.items():
                np.testing.assert_allclose(y,r[k][:len(y)],atol=1.e-6,rtol=0)
            if mode=='none' and r['fresh'].any():
                raise ValueError('Hidden radio used')
            save(job,mode,r,output)
            checks+=1
    print(yr,'validation',checks,flush=True)
    return output,checks


def worker(yr):
    with threadpool_limits(limits=1):
        return one(yr)


def ready():
    a=json.loads((OUT/'retrieval.json').read_text('utf8'))
    if a['source']!=version() or a['checks']!=189 or len(a['files'])!=811:
        raise ValueError('Unverified retrieval')
    return a


def load(job,m,a):
    return p.c.verified(file(job,'full' if m=='fast' else m),a['files'])


def main():
    out=dict(source=version(),files={},checks=0)
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as ex:
        for files,checks in ex.map(worker,('2022','2025','2019','2020','2018')):
            out['files'].update(files)
            out['checks']+=checks
    if version()!=out['source'] or out['checks']!=189 or len(out['files'])!=811:
        raise ValueError('Incomplete retrieval')
    (OUT/'retrieval.json').write_text(json.dumps(out,indent=2),'utf8')
    print('retrieval complete',len(out['files']))


if __name__=='__main__':
    main()
