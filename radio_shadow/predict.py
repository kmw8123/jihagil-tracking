"""Freeze development displays at every tick before any evaluation access."""
import numpy as np
from threadpoolctl import threadpool_limits
from . import streams as st,policy,train
from .survey import Survey

b=st.b


def source():
    return train.version()|st.signature()|st.code('training.json','policy.py','predict.py')


def file(job):
    return st.OUT/('policy-'+st.file(job).name)


def frozen():
    data=st.jsonfile(st.OUT/'policy.json')
    if data['code']!=source() or data['parent']!=st.ready() or len(data['files'])!=63:
        raise ValueError('Rebuild shadow policy')
    return data['files']


def get(job,files):
    path=file(job)
    if st.digest(path)!=files[path.name]:
        raise ValueError('Policy changed')
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def check(a,c,n):
    if set(a)!=set(c) or any(not np.array_equal(value[:n],c[k]) for k,value in a.items()):
        raise ValueError('Forecast looked ahead')


def main():
    ver=source()
    raw=st.ready()
    meta,models=train.ready()
    files=b.p.ready()
    atlas={}
    saved={}
    for job in b.p.pm.jobs():
        year=job[0]
        if year not in atlas:
            atlas[year]=Survey(b.p.train(year,files))
        w=st.get(job,raw)
        args=w['full'],w['none'],w['full_v']
        n=len(w['t'])//2
        out=policy.score(*args,atlas[year],models)
        check(out,policy.score(*(a[:n] for a in args),atlas[year],models),n)
        path=file(job)
        np.savez(path,**out)
        saved[path.name]=st.digest(path)
        if len(saved)%15==0:
            print(len(saved),'walks processed')
    if (len(saved)!=63 or ver!=source() or st.ready()!=raw or meta!=train.ready()[0] or
            b.p.ready()!=files):
        raise ValueError('Model or recording changed')
    st.dump(st.OUT/'policy.json',dict(code=ver,parent=raw,files=saved))
    print('verified',len(saved),'prefixes')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
