"""Freeze before scoring. No raw identifiers, coordinates, or fitted trees are exported."""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits
from altitude_transfer.pressure import require
from recovery_guard import run as previous
from recovery_map import replay,study
from route_transfer import site17 as site
from tracking.evaluate import evaluate
from . import model

HERE=Path(__file__).resolve().parent


def source():
    return replay.stamp('../recent_anchor/model.py ../recent_anchor/PLAN.md ../recent_anchor/run.py '
                        '../signal_sequence/pair.py ../signal_sequence/history.py ../local_radio17/model.py '
                        'controller.py ../tracking/evaluate.py ../recovery_guard/freeze.json '
                        '../deep_relock/freeze.json ../floor_response/freeze.json ../route_transfer/site17.py')


def signature(rows):
    h=sha256()
    for s,i,d,v in rows:
        h.update(f'{s}-{i}'.encode())
        for a in (d['t'],d['origin'],*(v[k] for k in model.ARMS)):
            require(not a.flags.writeable,'Writeable prediction')
            h.update(np.isfinite(a).tobytes())
            h.update(np.rint(np.nan_to_num(a,nan=0.)*1e6).astype('<i8').tobytes())
    return h.hexdigest()


def prepare():
    before=source()
    idx=site.ready()
    groups={s:site.training(s,idx) for s in site.SITES}
    reg,stats=model.train(groups)
    require(stats['records']==25,'Training size')
    print('Training',stats,flush=True)
    banks={s:model.gallery(r) for s,r in groups.items()}
    rows=[]
    summary=defaultdict(Counter)
    for (s,i,d,h),(a,j,tm,floor) in zip(replay.base.frozen(),replay.level_screens(),strict=True):
        require((s,i)==(a,j),'Development order')
        np.testing.assert_array_equal(floor['inertial'],h['previous'])
        w=site.load(s,site.codes(s,'validation')[i],idx)
        for k in ('origin','t'):
            np.testing.assert_array_equal(w[k],d[k])
            np.testing.assert_array_equal(tm[k],d[k])
            d[k].setflags(write=False)
        b=np.c_[h['weak'][:,:2],floor['hybrid'][:,2]]
        def pred(n):
            return model.predict(b[:n],model.local.inputs(w,n),banks[s],reg)
        full=pred(len(b))
        n=len(b)//2
        early=pred(n)
        for name,o in full.items():
            replay.old.validate_display(b,o)
            np.testing.assert_allclose(o[:n],early[name],rtol=0,atol=1e-7,equal_nan=True)
        views=dict(weak_hybrid=b,**full)
        for key,v in views.items():
            v.setflags(write=False)
            summary[key].update(replay.old.activity(b,v))
        rows.append((s,i,d,views))
        print('prefix',len(rows),flush=True)
    require(len(rows)==9 and before==source(),'Study changed')
    metadata=dict(train=stats,signature=signature(rows),source=before,dev=9,
                  motion=dict(summary),versions=dict(numpy=np.__version__,sklearn=sklearn.__version__))
    replay.old.save(HERE/'freeze.json',metadata)
    return rows


def grade(rows):
    frozen=json.loads((HERE/'freeze.json').read_text('utf8'))
    require(frozen['signature']==signature(rows) and frozen['source']==source(),'Different predictions')
    require([(s,i) for s,i,*_ in rows]==[(s,i) for s in site.SITES
            for i in range(len(site.codes(s,'validation')))],'Missing development walk')
    logs=defaultdict(list)
    labels=[]
    routes={}
    for s,i,d,v in rows:
        y=study.truth(s,i)
        group=routes.setdefault((s,study.undirected(study.seq(y))),len(routes))
        labels.extend([(group,int(np.any(np.diff(y[:,3]))),int(d['gyro']))]*(len(y)-1))
        for key,q in v.items():
            logs[key].append(evaluate(d['t'],q,y,d['origin']))
    x={k:np.vstack(b) for k,b in logs.items()}
    base=x[model.ARMS[0]]
    def group(mask):return {k:study.compare(base[mask],a[mask]) for k,a in x.items()}
    g,m,r=np.asarray(labels).T
    masks=dict(all=g>=0,multi=m==1,single=m==0,gyro=r==1,without=r==0,first=base[:,2]==1,same=base[:,2]==0)
    results=dict(groups={name:group(mask) for name,mask in masks.items()},
                 routes=[group(g==j) for j in range(len(routes))],signature=frozen['signature'])
    old=json.loads(previous.RESULT.read_text('utf8'))
    require(old['groups'].keys()==results['groups'].keys(),'Control keys')
    for name,g in old['groups'].items():
        require(g['weak_hybrid']==results['groups'][name]['weak_hybrid'],'Control changed '+name)
    for a,b in zip(old['routes'],results['routes'],strict=True):
        require(a['weak_hybrid']==b['weak_hybrid'],'Different route control')
    replay.old.save(HERE/'report.json',results)
    for name,res in results['groups']['all'].items():print(name,res)


if __name__=='__main__':
    with threadpool_limits(limits=1):grade(prepare())
