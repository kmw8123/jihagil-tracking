"""Run all causal screens first, then score them at the same development markers."""
import sys
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from segment_motion.evaluation import ev
from future_risk import trees
from magnetic_path.fit import motion
from . import model as m,fit,prepare,stamp,check,read,save

CASES=('none','sparse','full','research')
LOCKED=('off','sparse','full','dropout')
ARMS=('previous','always','rule','learned','joint','fixed02')


def version(mode,locked):
    name='common' if locked else mode
    keys='evaluate.py weights.json fit.json inputs-'+name+'.json ../tracking/evaluate.py '+(
        '../tracking/train.py ../recorder_channels/evaluate.py ../paired/score.py')
    if locked:
        keys+=' fixed.py fixed.json'
        if mode!='dropout':
            keys+=' ../moving_grid/schedule-'+mode+'.json'
    elif mode=='research':
        keys+=' ../magnetic_path/result-research.json'
    else:
        keys+=' ../reception_path/scores.json'
    return fit.version()|prepare.version()|stamp(keys)


def records(mode,locked):
    if not locked:
        yield from prepare.walks(mode)
        return
    from . import fixed
    index=fixed.ready()
    for s,i,w in prepare.walks('common'):
        f=fixed.load(s,i,index)
        for k in ('t','v'):
            np.testing.assert_array_equal(w[k],f[k])
        np.testing.assert_allclose(w['origin'],f['origin'],atol=1.e-8,rtol=0.)
        np.testing.assert_array_equal(w['base'][:,2],f['base'][:,2])
        yield s,i,dict(w,base=f[mode+'_view'],pulse=f[mode+'_pulse'])
    check(index==fixed.ready(),'Changed control input')


def run(w,n,bank,cut):
    d=m.design(*(w[k][:n] for k in ('t','v','base','target','score','pulse')))
    gain=trees.predict(bank,d['x'])
    weights=dict(rule=d['scale'],learned=m.accept(d,gain,cut,False),
                 joint=m.accept(d,gain,cut),fixed02=m.accept(d,gain,.02))
    out=dict(previous=d['base'],always=d['screen'])
    for k,x in weights.items():
        out[k]=m.blend(d,x)
    return out,dict(weights,gain=gain,age=d['age'],features=d['x'])


def replay(mode,locked,bank,cut):
    paths=[]
    tally=Counter()
    stats={k:Counter() for k in ARMS}
    for s,i,w in records(mode,locked):
        n=len(w['t'])
        screens,extra=run(w,n,bank,cut)
        smaller,prefix=run(w,n//2,bank,cut)
        for full,short in [(screens,smaller),(extra,prefix)]:
            for k in full:
                np.testing.assert_array_equal(full[k][:n//2],short[k])
        for k,path in screens.items():
            stats[k].update(motion(w['base'],path))
            stats[k].update(moved=int((abs(m.coord(path)-m.coord(w['base']))>.03).sum()))
            if k in extra:
                stats[k].update(enabled=int((extra[k]>0).sum()))
        paths.append((s,i,w['t'],w['origin'],screens,extra['age']))
        tally.update(walks=1,cuts=1,ticks=n,received=int(w['pulse'].any(1).sum()))
    check((tally['walks'],tally['ticks'])==(63,56533),'Lost walks')
    return paths,tally,stats


def group(scores,ids,mask):
    labels,clusters=np.unique(ids[mask],return_inverse=True)
    view={k:x[mask] for k,x in scores.items()}
    tables={k:ev.tables(a) for k,a in view.items()}
    delta={k:ev.paired(view['previous'],a,clusters) for k,a in view.items() if k!='previous'}
    return dict(routes=len(labels),scores=tables,delta=delta)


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


def baseline(mode,locked):
    if locked:
        if mode=='dropout':
            return None
        return read('../moving_grid/schedule-'+mode)['values']['support']['scores']
    if mode=='research':
        return read('../magnetic_path/result-research')['groups']['all']['scores']['previous']
    return read('../reception_path/scores')['scores'][mode+'_'+mode]


def main(mode,locked=False):
    check(mode in (LOCKED if locked else CASES),'Invalid development condition')
    src=version(mode,locked)
    weights=read('weights')
    cut=weights['threshold']
    check(weights['source']==fit.version() and cut in m.CUTS and cut==read('fit')['threshold'],'Stale gate')
    paths,counts,stats=replay(mode,locked,weights['model'],cut)
    groups=summarize(paths)
    control=baseline(mode,locked)
    table=groups['all']['scores']
    if control is not None:
        check(all(control[k]==v for k,v in table['previous'].items()),'Control mismatch')
    check(src==version(mode,locked),'Inputs changed')
    name=('locked-' if locked else 'result-')+mode
    save(name,dict(mode=mode,locked=locked,threshold=cut,source=src,primary='joint',
                   counts=counts,motion=stats,groups=groups))
    print(name,dict(counts),[(k,v['pass5']) for k,v in table.items()],
          groups['all']['delta']['joint']['5'],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='locked')
