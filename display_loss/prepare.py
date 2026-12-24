"""Prepare compact candidate features, verifying the upstream clock on every replay."""
from collections import Counter
import json,sys
import numpy as np
from threadpoolctl import threadpool_limits
from path_align import cache,fit as old,model as m
from radio_gate import prepare as first
from . import HERE,LOCAL,MODES,SITES,KINDS,stamp,save,read,check,digest

sv=old.sv
MAX_OFFSET=5.
WIDTH=37


def version(mode,training):
    key=('train-' if training else 'dev-')+mode
    sources=cache.version(mode,training)
    return stamp('PLAN.md __init__.py prepare.py ../path_align/model.py ../path_align/fit.py '
                 '../radio_gate/receiver.py ../path_align/'+key+'.json')|{'../path_align/'+k:v for k,v in sources.items()}


def encode(w,a,n):
    d=m.features(*old.args(w,a,n))
    valid=d['col']>=1
    row=d['row'][valid]
    col=d['col'][valid]
    f=d['x'][valid]
    delta=d['points'][row,col]-d['z'][row]
    gap=abs(delta)
    vec=delta/np.maximum(1.,gap/MAX_OFFSET)
    # No absolute locations, map indexes, waypoint distances or route IDs.
    x=[col==1,col==2,col>=3,f[:,4]/3.,f[:,6]/10.,f[:,8]/3.,f[:,9],f[:,13],
       f[:,14],f[:,18]/6.,gap/6.,np.abs(w['v'][row]),f[:,25],f[:,26],f[:,27],f[:,28],
       (f[:,30]-f[:,29])/4.,(f[:,33]-f[:,32])/4.,f[:,35]/4.]
    for idx in (36,46,56):
        x.extend([f[:,idx+1]/6.,f[:,idx+3]/4.,(f[:,idx+3]-f[:,idx+4])/4.,f[:,idx+5]/6.])
    for idx in (76,80,84):
        x.extend([f[:,idx],f[:,idx]-f[:,idx+2]])
    x=np.clip(np.column_stack(x),-3.,3.).astype('f4')
    check(x.shape==(len(row),WIDTH) and np.isfinite(x).all() and np.isfinite(vec).all(),'Bad input')
    return dict(x=x,row=row.astype('i4'),vec=vec,base=w['base'][:n],t=w['t'][:n],age=m.signals(
           w['t'][:n],w['pulse'][:n])['age'],reset=d['begin']==np.arange(n))


def feed(mode,train):
    if train:
        radio=mode=='research'
        idx=sv.ready() if radio else sv.sv.ready()['files']
        for s,i,w in cache.walks(mode,True):
            h=sv.load(s,i,idx) if radio else sv.sv.load(s,i,idx)
            np.testing.assert_array_equal(h['t'],w['t'])
            np.testing.assert_array_equal(h['v'],w['v'])
            yield s,i,w,dict(s=h[mode+'_s'],z=h[mode+'_z'],score=h[mode+'_q'])
    else:
        for (s,i,w),(site,j,a,_,base,origin,pulse) in zip(cache.walks(mode),first.inputs(mode),strict=True):
            check((s,i)==(site,j) and not {'marks','truth','z','POSI'}&set(w),'Wrong index')
            for x,y in ((w['base'],base),(w['origin'],origin),(w['pulse'],pulse),(w['t'],a['t']),(w['v'],a['v'])):
                np.testing.assert_array_equal(x,y)
            yield s,i,w,a


def build(mode,train):
    check(mode in (KINDS if train else MODES),'Wrong split')
    src=version(mode,train)
    key=('train-' if train else 'dev-')+mode
    folder=LOCAL/key
    folder.mkdir(parents=True,exist_ok=True)
    check(not folder.is_symlink() and not folder.resolve().is_relative_to(HERE.parent),'Private storage')
    index={}
    counts={s:Counter() for s in SITES}
    for s,i,w,a in feed(mode,train):
        n=len(w['t'])
        values=encode(w,a,n)
        if not train or i==0:
            cut=n//2
            early=encode(w,a,cut)
            for k,v in early.items():
                end=int(np.sum(values['row']<cut)) if k in ('row','vec','x') else cut
                np.testing.assert_array_equal(v,values[k][:end])
            counts[s].update(cuts=1)
        if train:
            y=w['marks']
            mark=w['t'].searchsorted(y[:,0],side='right')-1
            check((mark>=0).all() and (np.diff(mark)>0).all() and (y[:,0]-w['t'][mark]<=.501).all(),
                  'Wrong train alignment')
            same=w['base'][mark,2]==y[:,3]
            values.update(marks=y,truth=w['truth'],mark=mark,same=same)
            counts[s].update(marks=len(mark),eligible=int(same.sum()))
        else:
            values.update(origin=w['origin'])
        name,sha=cache.tr.write(folder,s,i,**values)
        index[name]=sha
        counts[s].update(ticks=n,walks=1,candidates=len(values['row']))
    total=sum(counts.values(),Counter())
    check((total['walks'],total['ticks'],total['cuts'])==((311,139021,5) if train else (63,56533,63))
          and src==version(mode,train),'Split changed')
    path=folder/'index.json'
    if path.exists():
        check(json.loads(path.read_text('utf8'))==index,'Different inputs')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(index,f,sort_keys=True)
    save(key,dict(source=src,index=digest(path),mode=mode,training=train,sites=counts,total=total))
    print(key,dict(total),flush=True)


def walks(mode,train=False):
    check(mode in (KINDS if train else MODES),'Split')
    key=('train-' if train else 'dev-')+mode
    d=read(key)
    root=LOCAL/key
    path=root/'index.json'
    check(version(mode,train)==d['source'] and digest(path)==d['index'],'Changed model inputs')
    index=json.loads(path.read_text('utf8'))
    for s in SITES:
        for i in range(d['sites'][s]['walks']):
            p=root/(s+'-'+str(i)+'.npz')
            check(digest(p)==index[p.name],'Changed local data')
            with np.load(p,allow_pickle=False) as f:
                yield s,i,dict(f)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        check(sys.argv[1] in ('train','dev'),'Expected train or dev')
        build(sys.argv[2],sys.argv[1]=='train')
