"""Create local, excluded-building magnetic traces for gate supervision."""
from collections import Counter
import json
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from magnetic_path import fit,model as m,steady
from sequence_match import samples
from . import HERE,LOCAL,KINDS,SITES,check,digest,read,stamp,save

sv=fit.sv
p=sv.rt.p


def version(mode):
    check(mode in KINDS,'Unknown condition')
    src=stamp('PLAN.md __init__.py training.py ../magnetic_path/fit-'+mode+'.json '
              '../magnetic_path/steady.py ../signal_sequence/history.py ../slot_signal/extract.py')
    src.update({'../magnetic_path/'+k:v for k,v in fit.version().items()})
    return src


def registered(site,mode,files):
    rows=p.train(site,files)
    for _,ref,test in sv.folds([w['mark'] for w in rows]):
        keys=samples.h.channels([rows[i] for i in ref]) if mode=='research' else None
        for i in test:
            w=rows[i]
            pulse=np.zeros((len(w['t']),2),bool) if keys is None else np.column_stack(
                [v.max(1)>0 for v in samples.raw(w,keys,'full')])
            yield w['t'],w['mark'][1:],pulse


def write(folder,site,j,**values):
    fn=folder/(site+'-'+str(j)+'.npz')
    if fn.exists():
        with np.load(fn,allow_pickle=False) as a:
            check(set(a.files)==set(values),'Stale keys')
            for k,value in values.items():
                np.testing.assert_array_equal(a[k],value)
    else:
        with fn.open('xb') as fd:
            np.savez_compressed(fd,**values)
    return fn.name,digest(fn)


def generate(mode):
    src=version(mode)
    doc=read('../magnetic_path/fit-'+mode)
    check(doc['source']==fit.version()|fit.stamp('weights-'+mode+'.json'),'Rebuild magnetic model')
    pfiles=p.ready()
    folder=LOCAL/mode
    folder.mkdir(parents=True,exist_ok=True)
    check(not folder.is_symlink() and not folder.resolve().is_relative_to(HERE.parent),'Local only')
    stats,rows,blocks=fit.collect(mode)
    check(stats==doc['sites'],'Changed training rows')
    out={}
    index={}
    for site in SITES:
        net=fit.train(blocks,site)
        tally=Counter()
        for j,(stream,aligned) in enumerate(zip(rows.pop(site),registered(site,mode,pfiles),strict=True)):
            a,base,data,y,z=stream
            t,marks,rx=aligned
            np.testing.assert_array_equal(t,a['t'])
            np.testing.assert_array_equal(y,marks)
            choice=m.choose(data,net.predict)
            target,score,col=choice
            screen,_=steady.apply(t,base,choice,a['v'],doc['threshold'])
            fit.motion(base,screen)
            present=np.isfinite(base).all(1)
            check(np.all(present|np.isnan(base).all(1)) and np.isfinite(a['v']).all(),'Invalid partial fix')
            tally.update(missing=int((~present).sum()))
            fn,sha=write(folder,site,j,t=t,v=a['v'],base=base,screen=screen,
                         target=target,score=score,pulse=rx,marks=y,truth=z)
            index[fn]=sha
            tally.update(fit.grade(base,screen,t,y,z))
            tally.update(ticks=len(t),received=int(rx.any(1).sum()))
        check(tally['marks']==stats[site]['marks'] and tally['walks']==stats[site]['walks'],'Lost labels')
        out[site]=dict(tally)
        print(mode,site,out[site],flush=True)
    check(src==version(mode) and pfiles==p.ready() and len(index)==311,'Changed data')
    path=folder/'manifest.json'
    if path.exists():
        check(json.loads(path.read_text('utf8'))==index,'Stale index')
    else:
        with path.open('x',encoding='utf8',newline='\n') as fp:
            json.dump(index,fp)
    save('train-'+mode,dict(source=src,index=digest(path),mode=mode,sites=out,
          total=sum(map(Counter,out.values()),Counter())))


def ready(mode):
    src=version(mode)
    doc=read('train-'+mode)
    root=LOCAL/mode
    check(src==doc['source'] and digest(root/'manifest.json')==doc['index'],'Stale weights')
    return json.loads((root/'manifest.json').read_text('utf8'))


def streams(mode,site,index):
    check(site in SITES and mode in KINDS,'Unsupported data')
    for j in range(read('train-'+mode)['sites'][site]['walks']):
        path=LOCAL/mode/(site+'-'+str(j)+'.npz')
        check(digest(path)==index[path.name],'Changed record')
        with np.load(path,allow_pickle=False) as f:
            yield dict(f)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        generate(sys.argv[1])
