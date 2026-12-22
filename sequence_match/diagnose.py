"""After deployment-like replay, audit coverage of the immediately preceding walk segment."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from signal_match.score import known,seq,undirected
from . import evaluate,collect as c,policy,features
from .collect import p


def output():
    a=json.loads((c.OUT/'output.json').read_text('utf8'))
    if (a['source']!=evaluate.version() or len(a['files'])!=252
        or p.hashfile(evaluate.learn.WEIGHTS)!=a['weights']):
        raise ValueError('Stale predictions')
    return a


def load(job,m,a):
    if job not in p.pm.jobs() or m not in p.c.MODES:
        raise ValueError('Development only')
    return p.c.verified(c.OUT/f'output-{job[0]}-{job[2]}-{m}.npz',a['files'])


def subsets(yr,y,pressure):
    labels=seq(y)
    _,edges,routes=known(yr)
    paired=np.array([undirected(a) in edges for a in zip(labels,labels[1:])])
    change=y[1:,3]!=y[:-1,3]
    return dict(all=np.ones(len(labels)-1,bool),familiar=paired,unseen=~paired,
                no_pressure=np.full(len(paired),not pressure),pressure=np.full(len(paired),pressure),
                hand_protocol=np.full(len(paired),yr in ('2018','2019')),
                unfamiliar_same_floor=~paired&~change,familiar_same_floor=paired&~change,
                transition=change,survey_route=np.full(len(paired),undirected(labels) in routes))


def count(a,views,d,i,truth,y,sub,out):
    def hit(x):
        return (x[i,2]==y[1:,3])&(abs(features.xy(x)[i]-truth)<=5.)
    base=hit(views['baseline'])
    ok=hit(views['value'])
    strict=hit(views['strict'])
    stationary=hit(np.broadcast_to(views['baseline'][0],views['baseline'].shape))
    same=views['baseline'][i,2]==y[1:,3]
    close=(abs(a['z'][i]-truth[:,None])<=5.)&a['valid'][i]&same[:,None]
    q=(abs(d['first'][i]-truth)<=5.)&(d['peak'][i]>0)&same
    best=(abs(d['goal'][i]-truth)<=5.)&(d['conf'][i]>0)&same
    for name,mask in sub.items():
        def n(b):
            return int((mask&b).sum())
        out.setdefault(name,Counter()).update(marks=int(mask.sum()),floor=n(same),baseline=n(base),value=n(ok),strict=n(strict),stationary=n(stationary),
            raw=n(close[:,0]),quality=n(q),choose=n(best),pool=n(close.any(1)),
            eligible=n(d['trust'][i]),could_gain=n(~base&close.any(1)),wrong_choice=n(base&~best&d['trust'][i]),
            possible_request=n(~base&best&d['trust'][i]),gain=n(ok&~base),loss=n(base&~ok))


def main():
    files=p.c.load('control')['files']
    training=Counter()
    for year in p.YEARS:
        for j,y in enumerate(p.train_fixes(year)):
            w=p.c.inputs((year,'train',j),files)
            s=w['on']
            i,t=p.pm.clock(w,y)
            ok=s[i,2]==y[1:,3]
            training.update(marks=len(i),floor=int(ok.sum()),pass5=int((ok&(abs(features.xy(s)[i]-t)<=5.)).sum()))
    a=output()
    info=c.ready()
    modes={m:{} for m in p.c.MODES}
    for job in p.pm.jobs():
        w=p.c.inputs(job,files)
        traces={}
        for j,m in enumerate(p.c.MODES):
            r=c.load(job,m,info)
            traces[m]=policy.choose(w[m],w['v'][j],r,load(job,m,a))
        with np.load(p.pm.source(job),allow_pickle=False) as raw:
            y=raw['POSI']
        i,t=p.pm.clock(w,y)
        with np.load(p.pm.cache(job,'full'),allow_pickle=False) as q:
            pressure=bool(q['pressure'])
        sub=subsets(job[0],y,pressure)
        for m in p.c.MODES:
            count(*traces[m],i,t,y,sub,modes[m])
    print('proxy',training)
    print('fast',modes['fast'])
    result=dict(source=p.hashfile(c.HERE/'diagnose.py'),evaluation=a['source'],proxy=training,modes=modes)
    (c.HERE/'coverage.json').write_text(json.dumps(result,indent=2)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
