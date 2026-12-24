"""Pure query replay. Model training and scoring are run separately."""
import sys,json
import numpy as np
from collections import Counter
from threadpoolctl import threadpool_limits
from . import train,LOCAL,stamp,save,read,check,digest
from .train import graph as wp

ROOT=LOCAL/'replays'
KEYS=('previous','augmented','blend')


def version(mode):
    check(mode in train.MODES,'Schedule')
    return train.version()|stamp('replay.py fit-'+mode+'.json ../walk_graph/filter.py '
          '../walk_graph/stream-'+mode+'.json ../moving_grid/generate.py ../route_transfer/infer.py')


def run(atlas,p,a,fresh):
    chain=wp.transition.Chain(atlas,True)
    screen=wp.transition.Screen()
    out=a['base'].copy()
    raw=out.copy()
    quality=np.empty((len(p),6))
    for j in range(0,len(p),180):
        for i,b in enumerate(atlas.encode(p[j:j+180]),j):
            m=a['base'][i]
            z,x=chain.tick(m,a['v'][i],b,bool(fresh[i]))
            y=screen.tick(m,a['v'][i],z,x)
            quality[i]=x
            if y is not None:
                out[i,:2]=y.real,y.imag
                raw[i,:2]=z.real,z.imag
    return out,raw,quality


def path(s,i):
    check(s in (*wp.SITES,*wp.EXTRA) and 0<=i<wp.count(s),'Development only')
    return ROOT/(s+'-'+str(i)+'.npz')


def main(mode):
    src=version(mode)
    sig=wp.inputs(mode)
    old=wp.ready(mode)
    ROOT.mkdir(exist_ok=True,parents=True)
    check(not ROOT.is_symlink() and not ROOT.is_relative_to(train.HERE.parent),'Private outputs')
    idx={}
    total=Counter()
    for s in wp.sites(mode):
        net=wp.network(s,mode)
        alt=train.load(s,mode)
        for k in ('points','centres'):
            np.testing.assert_array_equal(net[k],alt[k])
        atlas=wp.transition.Map(wp.learn.load(s),net)
        keys=wp.g.learn.h.channels(wp.learn.rows_for(s,sig[0]))
        for i,w,view in wp.data(mode,s,*sig):
            a={k:view[k] for k in ('base','v','t')}
            saved=wp.load(mode,s,i,old)
            for k in a:
                np.testing.assert_array_equal(saved[k],a[k])
            p,fresh=wp.score_stream(w,a,net,mode,keys)
            q,avail=wp.score_stream(w,a,alt,mode,keys)
            np.testing.assert_array_equal(fresh,avail)
            np.testing.assert_array_equal(fresh,saved['fresh'])
            result=dict(previous=saved['graph'],raw_previous=saved['raw_graph'],
                        q_previous=saved['x_graph'],t=a['t'],origin=saved['origin'],v=a['v'])
            n=len(p)//2
            for name,prob in [('augmented',q),('blend',(q+p)*.5)]:
                outputs=run(atlas,prob,a,fresh)
                part=run(atlas,prob[:n],{k:x[:n] for k,x in a.items()},fresh[:n])
                for x,y in zip(part,outputs,strict=True):
                    np.testing.assert_allclose(x,y[:n],rtol=0.,atol=1.e-7,equal_nan=True)
                result[name],result['raw_'+name],result['q_'+name]=outputs
                np.testing.assert_array_equal(outputs[0][:,2],result['previous'][:,2])
                np.testing.assert_array_equal(np.isfinite(outputs[0]),np.isfinite(result['previous']))
            f=path(s,i)
            if f.exists():
                with np.load(f,allow_pickle=False) as data:
                    for k,x in result.items():
                        np.testing.assert_array_equal(x,data[k])
            else:
                np.savez(f,**result)
            idx[f.name]=digest(f)
            total.update(walks=1,ticks=len(p),cuts=2,missing=int((~np.isfinite(a['base'][:,2])).sum()))
        print(mode,s,dict(total),flush=True)
    check(src==version(mode),'Changed source')
    f=ROOT/(mode+'.json')
    if f.exists():
        check(json.loads(f.read_text('utf8'))==idx,'Changed paths')
    else:
        f.write_text(json.dumps(idx,sort_keys=True),'utf8')
    save('freeze-'+mode,dict(source=src,counts=total,index=digest(f)))


def ready(mode):
    f=ROOT/(mode+'.json')
    r=read('freeze-'+mode)
    check(r['source']==version(mode) and digest(f)==r['index'],'Stale output')
    return json.loads(f.read_text('utf8'))


def rows(mode):
    idx=ready(mode)
    for s in wp.sites(mode):
        for i in range(wp.count(s)):
            f=path(s,i)
            check(idx[f.name]==digest(f),'Replay changed')
            with np.load(f,allow_pickle=False) as a:
                yield s,i,dict(a)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
