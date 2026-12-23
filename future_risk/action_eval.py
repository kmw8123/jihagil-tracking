"""Frozen evaluation of the learned four-second action with continuous assimilation."""
from collections import Counter,defaultdict
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from . import evaluate as ev0,action,action_fit as train,check,read,trees,stamp,save,HERE,digest

ev=ev0.ev


def forecast(mode,model,risk):
    stats=defaultdict(Counter)
    counts=Counter()
    records=[]
    for site,i,a,view,old,origin in ev0.prior.inputs(mode):
        def predict(n):
            data={k:v[:(n+1)//2] if k in ('z','score') else v[:n] for k,v in a.items()
                  if k in ('v','s','score','z')}
            good,start,choices=action.choices(data,view[:n],old[:n],mode!='phone',model,risk)
            return {k:action.play(data['v'],old[:n],good,start,cmd) for k,cmd in choices.items()}
        outcomes=predict(len(old))
        paths=dict(previous=old)
        for k,(path,count) in outcomes.items():
            paths[k]=path
            stats[k].update(count)
        for cut in (len(old)//2,len(old)//2+1):
            for k,(path,_) in predict(cut).items():
                np.testing.assert_array_equal(paths[k][:cut],path)
            counts.update(cuts=1)
        counts.update(walks=1,ticks=len(old))
        records.append((site,i,a['t'],origin,paths))
        if i==0:
            print(mode,site,flush=True)
    return records,stats,counts


def grade(mode,records):
    tables=defaultdict(list)
    motion=defaultdict(Counter)
    routes={}
    ids=[]
    for site,i,t,origin,paths in records:
        y=ev.truth(site,i)
        way=ev.points(y)
        ids.extend([routes.setdefault((site,min(way,way[::-1])),len(routes))]*(len(y)-1))
        for name,path in paths.items():
            tables[name].append(ev.evaluate(t,path,y,origin))
            motion[name].update(ev.motion(paths['previous'],path))
    joint={k:np.vstack(rows) for k,rows in tables.items()}
    previous=joint['previous']
    changed=previous[:,2].astype(bool)
    # A multi-level walk includes its same-floor marks as well.
    multi=np.concatenate([np.full(len(x),x[:,2].any()) for x in tables['previous']])
    groups={}
    for tag,mask in [('all',np.ones(len(ids),bool)),('multi',multi),('single',~multi),('changed',changed)]:
        if not mask.any():
            continue
        route=np.unique(np.asarray(ids)[mask],return_inverse=True)[1]
        scores={k:ev.tables(q[mask]) for k,q in joint.items()}
        delta={k:ev.paired(previous[mask],q[mask],route) for k,q in joint.items() if k!='previous'}
        groups[tag]=dict(scores=scores,delta=delta,routes=len(set(route)))
        ref=read('result-'+mode)['groups'][tag]
        check(scores['previous']==ref['scores']['previous'] and ref['routes']==groups[tag]['routes'],
              'Previous output changed')
    print(mode,[(k,d['pass3'],d['pass5'],groups['multi']['scores'][k]['pass5'],motion[k]['reverse'])
                for k,d in groups['all']['scores'].items()],flush=True)
    return groups,motion


def main(mode):
    check(mode in ev0.MODES,'Unknown mode')
    key='phone' if mode=='phone' else 'research'
    src=ev0.version(mode,key)|train.version()|stamp('action_eval.py action-training-'+key+
                           '.json action-weights-'+key+'.json result-'+mode+'.json')
    training=read('action-training-'+key)
    check(training['source']==train.version() and training['weights']==digest(HERE/('action-weights-'+key+'.json')),
          'Different weights')
    records,stats,counts=forecast(mode,read('action-weights-'+key),trees.load(key)[4])
    groups,motion=grade(mode,records)
    check(src==stamp(' '.join(src)),'Changed sources')
    save('action-result-'+mode,dict(source=src,mode=mode,activity=stats,counts=counts,
                                   groups=groups,motion=motion,primary='selected'))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
