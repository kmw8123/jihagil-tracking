"""Change only the existing online grid filter on one fixed no-radio replay."""
import json
from collections import Counter
from itertools import chain
from threadpoolctl import threadpool_limits
import numpy as np
from route_transfer import online_check
from path_align import aligned
from . import LOCAL,HERE,SITES,prepare as p,stamp,digest,read,save,check

FOLDER=LOCAL/'dev-legacy-filter'


def version():
    return p.version('none',False)|stamp('FILTER.md filter_inputs.py dev-none.json '
                 '../route_transfer/online_check.py ../route_transfer/online.py')


def main():
    src=version()
    files=p.cache.tr.p.ready()
    index={}
    sizes={s:Counter() for s in SITES}
    FOLDER.mkdir(exist_ok=True,parents=True)
    check(not FOLDER.is_symlink() and not FOLDER.resolve().is_relative_to(HERE.parent),'Cache')
    for s,i,a,_,base,origin,pulse in p.first.inputs('none'):
        if i==0:
            train=p.cache.tr.p.train(s,files)
            atlas=aligned.Atlas(list(chain.from_iterable(aligned.routes(w) for w in train)))
        check(not pulse.any(),'Wireless input')
        control,_=online_check.replay('research',a['s'],a['v'],a)
        np.testing.assert_array_equal(control,base)
        candidate,_=online_check.replay('phone',a['s'],a['v'],a)
        np.testing.assert_array_equal(candidate[:,2],base[:,2])
        raw=p.cache.tr.p.load((s,'validation',i),files)
        check(not {'mark','POSI','z'}&set(raw),'Label')
        np.testing.assert_array_equal(a['t'],raw['t'])
        def predict(view):
            n=len(view)
            args=(a['t'][:n],a['v'][:n],view,raw['mag'][:n],raw['valid'][:n])
            points,info=aligned.replay(atlas,*args)
            w=dict(t=args[0],v=args[1],base=view,pulse=pulse[:n],p=points,info=info)
            return p.encode(w,a,n)
        values=predict(candidate)
        cut=len(base)//2
        short,_=online_check.replay('phone',a['s'][:cut],a['v'][:cut],a)
        np.testing.assert_array_equal(short,candidate[:cut])
        for k,v in predict(short).items():
            np.testing.assert_array_equal(v,values[k][:len(v)])
        name,sha=p.cache.tr.write(FOLDER,s,i,**values,origin=origin)
        index[name]=sha
        sizes[s].update(walks=1,cuts=1,ticks=len(base),changed=int(
             (np.linalg.norm(base[:,:2]-candidate[:,:2],axis=1)>.03).sum()))
        if i==0:
            print(s,len(index),flush=True)
    c=sum(sizes.values(),Counter())
    check(c['walks']==63 and c['ticks']==56533 and files==p.cache.tr.p.ready() and
          src==version(),'Coverage')
    path=FOLDER/'index.json'
    if path.exists():
        check(json.loads(path.read_text('utf8'))==index,'Cache mismatch')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(index,f,sort_keys=True)
    save('filter_inputs',dict(source=src,index=digest(path),sites=sizes,total=c))
    print('legacy filter',dict(c),flush=True)


def walks():
    d=read('filter_inputs')
    p=FOLDER/'index.json'
    check(d['source']==version() and d['index']==digest(p),'Stale replay')
    index=json.loads(p.read_text('utf8'))
    for s in SITES:
        for i in range(d['sites'][s]['walks']):
            f=FOLDER/(s+'-'+str(i)+'.npz')
            check(digest(f)==index[f.name],'Stale forecasts')
            with np.load(f,allow_pickle=False) as data:
                yield s,i,dict(data)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
