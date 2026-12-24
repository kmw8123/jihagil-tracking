"""Freeze causal predictions on all development walks before reading any labels."""
from collections import Counter
from threadpoolctl import threadpool_limits
import numpy as np
import sys
from tracking.train import xy
from future_risk import trees
from radio_gate import prepare
from radio_gate.evaluate import ev,group
from radio_gate.receiver import signals
from magnetic_path.fit import motion
from . import model as m,cache,fit,MODES,check,stamp,read,save

ARMS=('previous',*m.GROUPS,'positive')


def version(mode):
    return fit.version()|cache.version(mode,False)|stamp('evaluate.py fit.json weights.json '
           '../radio_gate/evaluate.py ../tracking/train.py ../paired/score.py ../tracking/evaluate.py '
           '../recorder_channels/evaluate.py dev-'+mode+'.json ../radio_gate/result-'+mode+'.json')


def run(w,a,n,bank,cut):
    d=m.features(*fit.args(w,a,n))
    q=m.choices(d,lambda x:trees.predict(bank,x))
    screens={'previous':d['base']}
    counts={}
    for k in ARMS[1:]:
        screens[k],counts[k]=m.display(d,w['v'][:n],q['joint' if k=='positive' else k],
                                       0. if k=='positive' else cut)
    return screens,counts,q,d['points']


def replay(mode,bank,cut):
    rows=[]
    evidence=[]
    activity={k:Counter() for k in ARMS}
    counts=Counter()
    for (s,i,w),(site,j,a,_,base,origin,pulse) in zip(cache.walks(mode),prepare.inputs(mode),strict=True):
        check((s,i)==(site,j) and not {'marks','truth','z'}&set(w),'Input order or annotation')
        for x,y in [(w['t'],a['t']),(w['v'],a['v']),(w['base'],base),(w['origin'],origin),(w['pulse'],pulse)]:
            np.testing.assert_array_equal(x,y)
        n=len(base)
        out,used,q,points=run(w,a,n,bank,cut)
        short,_,early,subset=run(w,a,n//2,bank,cut)
        np.testing.assert_array_equal(subset,points[:n//2])
        for k,path in out.items():
            np.testing.assert_array_equal(path[:n//2],short[k])
            activity[k].update(motion(base,path))
            activity[k].update(enabled=used.get(k,0),moved=int((abs(m.coord(path)-m.coord(base))>.03).sum()))
        for k in q:
            for x,y in zip(q[k],early[k],strict=True):
                np.testing.assert_array_equal(x[:n//2],y)
        best,score,col=q['joint']
        counts.update(walks=1,cuts=1,ticks=n,track=int(((score>cut)&(col==1)).sum()),
                      center=int(((score>cut)&(col==2)).sum()),grid=int(((score>cut)&(col>=3)).sum()))
        evidence.append((points,best,score))
        rows.append((s,i,w['t'],origin,out,signals(w['t'],pulse)['age']))
    check(counts['walks']==63 and counts['ticks']==56533,'Development coverage')
    return rows,evidence,activity,counts


def summarize(paths):
    rows={k:[] for k in ARMS}
    ids,age,hand,multi,under=[],[],[],[],[]
    routes={}
    for s,i,t,origin,out,rx in paths:
        y=ev.truth(s,i)
        for k,v in out.items():
            rows[k].append(ev.evaluate(t,v,y,origin))
        way=ev.points(y)
        n=len(y)-1
        ids.extend([routes.setdefault((s,min(way,way[::-1])),len(routes))]*n)
        j=t.searchsorted(y[1:,0],side='right')-1
        check((j>=0).all(),'Missing timeline')
        age.extend(rx[j])
        multi.extend([bool((np.diff(y[:,3])!=0).any())]*n)
        hand.extend([s in ('2018','2019')]*n)
        under.extend(y[1:,3]<0)
    scores={k:np.concatenate(v) for k,v in rows.items()}
    multi,age=np.array(multi),np.array(age)
    masks=dict(all=np.ones(len(ids),bool),single=~multi,multi=multi,changed=scores['previous'][:,2]==1,
               hand_protocol=np.array(hand),below_zero=np.array(under),fresh=age<5.,
               fading=(age>=5.)&(age<20.),silent=age>=20.)
    check((len(routes),len(ids),sum(multi),sum(hand),sum(masks['changed']))==(25,691,475,260,98),
          'Unexpected development set')
    return {k:group(scores,np.array(ids),mask) for k,mask in masks.items() if mask.any()}


def diagnosis(paths,evidence,cut):
    cases={'all':Counter(),'multi':Counter(),'single':Counter()}
    for (s,i,t,origin,out,_),(p,best,score) in zip(paths,evidence,strict=True):
        y=ev.truth(s,i)
        key='multi' if np.any(np.diff(y[:,3])!=0) else 'single'
        j=t.searchsorted(y[1:,0],side='right')-1
        z=xy(y[1:],origin)
        truth=z[:,0]+1j*z[:,1]
        old=out['previous'][j]
        same=old[:,2]==y[1:,3]
        wrong=same&(abs(m.coord(old)-truth)>5.)
        hits=abs(p[j]-truth[:,None])<=5.
        raw=(abs(best[j]-truth)<=5.)&np.isfinite(score[j])
        has=hits[:,1:].any(1)
        signal=hits[:,3:].any(1)
        align=hits[:,1:3].any(1)
        allowed=score[j]>cut
        shown=abs(m.coord(out['joint'][j])-truth)<=5.
        metrics=dict(same_wrong=wrong,fresh=wrong&hits[:,0],grid=wrong&signal,align=wrong&align,
                     extra=wrong&align&~signal,both=wrong&align&signal,available=wrong&has,
                     picked=wrong&raw,above=wrong&raw&allowed,shown=wrong&shown,
                     outside=wrong&shown&~has,lost=same&~wrong&~shown)
        for k in ('all',key):
            cases[k].update({name:int(value.sum()) for name,value in metrics.items()})
    return cases


def main(mode):
    check(mode in MODES,'Development only')
    src=version(mode)
    net=read('weights')
    cut=net['threshold']
    check(cut==read('fit')['threshold'] and net['source']==fit.version(),'Changed training')
    paths,evidence,stats,counts=replay(mode,net['model'],cut)
    groups=summarize(paths)
    stages=diagnosis(paths,evidence,cut)
    prev=read('../radio_gate/result-'+mode)
    for tag,g in groups.items():
        ref=prev['groups'][tag]
        check(g['routes']==ref['routes'] and g['scores']['previous']==ref['scores']['previous'],'Baseline')
    check(src==version(mode),'Inputs changed')
    save('result-'+mode,dict(source=src,threshold=cut,mode=mode,primary='joint',groups=groups,
                             diagnosis=stages,motion=stats,counts=counts))
    print(mode,[(k,x['pass3'],x['pass5']) for k,x in groups['all']['scores'].items()],
          dict(stages['multi']),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
