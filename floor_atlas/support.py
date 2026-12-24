"""Evaluate graph support only after fitting and scoring; never input reference coverage."""
from collections import Counter,defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer import evaluate as ev
from signal_match.score import seq,undirected
from . import replay,joint,gate,read,stamp,save,check,SITES


def support(surveys):
    points=set()
    edges=set()
    runs=set()
    for y in surveys:
        a=seq(y)
        points.update(a)
        runs.add(undirected(a))
        edges.update(undirected(pair) for pair in zip(a,a[1:]))
    return points,edges,runs


def bins(mark,atlas):
    a=seq(mark)
    points,edges,runs=atlas
    common=undirected(a) in runs
    out=[]
    for p,q in zip(a,a[1:]):
        out.append('repeated' if common else 'edge' if undirected((p,q)) in edges
                   else 'point' if q in points else 'unseen')
    return np.array(out)


def tally(total,groups,ok,exact):
    for k in np.unique(groups):
        m=groups==k
        total[str(k)].update(points=int(m.sum()),pass5=int(ok[m].sum()),floor=int(exact[m].sum()))


def main():
    src=replay.version()|stamp('train.json validation.json results.json support.py joint.py gate.py '
              '../route_transfer/evaluate.py ../tracking/evaluate.py')
    idx=replay.s.ready()
    maps={}
    for s in SITES:
        a=replay.s.load(s,'train',idx)
        maps[s,'validation']=support([w['mark'] for w in a])
        for ref,q in replay.groups(a,True):
            m=support([a[i]['mark'] for i in ref])
            for i in q:
                maps[s,'train',i]=m
    table={}
    for split in ('train','validation'):
        total=defaultdict(Counter)
        for s,i,w,r in replay.walks(split):
            _,z,f=joint.measure(w,r)
            point,level,_=joint.expand(w,z,f,f)
            path=np.c_[point.real,point.imag,level]
            path[0,:2]=[w['begin'].real,w['begin'].imag]
            if split=='train':
                y=w['mark']
                atlas=maps[s,split,i]
            else:
                y=ev.truth(s,i)
                atlas=maps[s,split]
            group=bins(y,atlas)
            check('repeated' not in group,'Repeated route')
            e=ev.evaluate(w['t'],path,y,w['origin'])
            tally(total,group,(e[:,0]<=5)&(e[:,1]==1),e[:,1]==1)
        size=sum(total.values(),Counter())
        check(size['points']==(4032 if split=='train' else 691),'Missing groups')
        if split=='validation':
            original=read('results')['conditions']['masked_all']['groups']['all']['map']
            check(size['pass5']==original['pass5'] and size['floor']==original['floor'],'Unmatched counts')
        table[split]=dict(total=size,coverage=dict(total))
        print(split,dict(total),flush=True)
    save('support',dict(source=src,parts=table))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
