"""Exploratory replay of how quickly to release an old correction."""
import sys
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import evaluate as e,model as m,decision,MODES,stamp,read,save,check

RULES=('reset','fixed','half')


def version(mode):
    return e.version(mode)|stamp('RELEASE.md release.py decision.py decision-research.json result-'+mode+'.json')


def release(d,v,p,use,rule):
    check(rule in RULES,'Release only')
    z=d['z']
    out=d['base'].copy()
    acc=0j
    last=None
    for i in range(len(v)):
        if i==d['begin'][i]:
            acc=0j
        if not np.isfinite(out[i,2]):
            continue
        if i>d['begin'][i]:
            distance=abs(z[i]-z[i-1])
            if use[i]:
                acc+=m.cap(.45*(p[i]-z[i]-acc),min(.35,.42*distance))
            elif rule=='reset':
                acc=0j
            elif rule=='fixed':
                acc+=m.cap(-acc,.35)
            else:
                acc+=m.cap(-acc,.5*distance)
        goal=z[i]+acc
        pos=goal if last is None else pos+m.cap(goal-pos,1.5*(i-last))
        last=i
        out[i,:2]=pos.real,pos.imag
    return out


def replay(mode):
    wts=read('weights')
    rows=[]
    stats={k:Counter() for k in ('previous','joint',*RULES)}
    for (s,i,w),(site,j,a,_,base,origin,_) in zip(e.cache.walks(mode),e.prepare.inputs(mode),strict=True):
        check((site,j)==(s,i),'Order changed')
        np.testing.assert_array_equal(w['base'],base)
        n=len(base)
        d=m.features(*e.fit.args(w,a,n))
        choice=m.choices(d,lambda x:e.trees.predict(wts['model'],x))['joint']
        screen,used=m.display(d,w['v'],choice,wts['threshold'])
        flags=decision.stages(d,w['v'],choice,wts['threshold'],screen)['use']
        check(int(flags.sum())==used,'Confirmations changed')
        shown={'previous':base,'joint':screen}
        for k in RULES:
            shown[k]=release(d,w['v'],choice[0],flags,k)
            cut=n//2
            prefix=release({key:d[key][:cut] for key in ('z','begin','base')},
                           w['v'][:cut],choice[0][:cut],flags[:cut],k)
            np.testing.assert_array_equal(shown[k][:cut],prefix)
        for k,x in shown.items():
            stats[k].update(e.motion(base,x))
            stats[k].update(residual=int(((abs(m.coord(x)-m.coord(base))>.03)&~flags).sum()))
        rows.append((s,i,w['t'],origin,shown))
    check(len(rows)==63,'Lost walk')
    return rows,stats


def score(rows):
    raw=[]
    masks=[]
    ids=[]
    routes={}
    for site,i,t,origin,shown in rows:
        y=e.ev.truth(site,i)
        way=e.ev.points(y)
        ids.extend([routes.setdefault((site,min(way,way[::-1])),len(routes))]*(len(y)-1))
        masks.extend([bool((np.diff(y[:,3])!=0).any())]*(len(y)-1))
        raw.append({k:e.ev.evaluate(t,x,y,origin) for k,x in shown.items()})
    a={k:np.concatenate([r[k] for r in raw]) for k in raw[0]}
    multi=np.array(masks)
    groups={}
    for tag,mask in dict(all=np.ones(len(ids),bool),multi=multi,single=~multi,changed=a['joint'][:,2]==1).items():
        g=e.group(a,np.array(ids),mask)
        index=np.unique(np.array(ids)[mask],return_inverse=True)[1]
        g['release']={k:e.ev.paired(a['joint'][mask],a[k][mask],index) for k in RULES}
        groups[tag]=g
    return groups


def main(mode):
    check(mode in MODES,'Development only')
    src=version(mode)
    rows,stats=replay(mode)
    groups=score(rows)
    original=read('result-'+mode)
    for key,g in groups.items():
        check(all(g['scores'][k]==original['groups'][key]['scores'][k] for k in ('joint','previous')),
              'Different control')
    check(src==version(mode),'Changed release inputs')
    save('release-'+mode,dict(mode=mode,source=src,exploratory=True,cuts=63,
                             motion=stats,groups=groups))
    print(mode,[(k,q['pass3'],q['pass5'],groups['multi']['scores'][k]['pass5'],
                 stats[k]['reverse'],stats[k]['residual']) for k,q in groups['all']['scores'].items()],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
