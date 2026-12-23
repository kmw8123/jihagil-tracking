"""Train for the utility of two possible screen actions on building-held predictions."""
import json
from collections import Counter
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn import __version__
from threadpoolctl import threadpool_limits
from . import fit,action,held,check,stamp,trees,SITES,HERE,digest,save

sv=fit.sv


def version():
    return fit.version()|stamp('action_fit.py ACTION.md action.py held.py held.json trees.py')


def samples(mode):
    idx=held.ready()
    cache=sv.ready() if mode=='research' else sv.sv.ready()
    files=sv.rt.p.ready()
    records=[]
    sites={}
    for site in SITES:
        counts=Counter()
        for i,w in enumerate(sv.rt.p.train(site,files)):
            h=sv.load(site,i,cache) if mode=='research' else sv.sv.load(site,i,cache['files'])
            final=held.load(site,i,idx)
            for t in (final['t'],h['t']):
                np.testing.assert_array_equal(t,w['t'])
            np.testing.assert_array_equal(h['v'],w['v'])
            view=h[mode+'_view']
            np.testing.assert_array_equal(view[:,2],final[mode][:,2])
            a=dict(s=h[mode+'_s'],v=h['v'],t=h['t'],z=h[mode+'_z'],score=h[mode+'_q'])
            block,stats=action.train(a,view,final[mode],w['mark'][1:],w['z'][1:],mode=='research')
            records.append(block)
            counts.update(stats)
        sites[site]=counts
        print(mode,site,counts['rows'],flush=True)
    check(len(records)==311 and idx==held.ready() and files==sv.rt.p.ready()
          and cache==(sv.ready() if mode=='research' else sv.sv.ready()),'Cache mismatch')
    return sites,[np.concatenate(v) for v in zip(*records,strict=True)]


def main(mode):
    check(mode in ('research','phone'),'Unsupported input')
    src=version()
    sites,(x,y,w)=samples(mode)
    total=sum(sites.values(),Counter())
    check(x.shape==(total['pairs'],201) and np.isclose(w.sum(),total['rows'])
          and total['marks']==4032,'Sample counts')
    models={}
    parity={}
    for k,name in enumerate(('half','full')):
        m=HistGradientBoostingRegressor(random_state=714911,max_iter=72,learning_rate=.065,
            max_leaf_nodes=9,min_samples_leaf=88,l2_regularization=5.,early_stopping=False)
        m.fit(x,y[:,k],sample_weight=w/w.mean())
        models[name]=fit.serialize(m,name)
        parity[name]=float(abs(m.predict(x)-trees.predict(models[name],x)).max())
        check(parity[name]<1.e-12,'Tree export error')
    path=HERE/('action-weights-'+mode+'.json')
    check(src==version(),'Inputs changed')
    with path.open('x',encoding='utf8',newline='\n') as f:
        json.dump(models,f,allow_nan=False,separators=(',',':'))
        f.write('\n')
    save('action-training-'+mode,dict(mode=mode,source=src,sites=sites,total=total,walks=311,
          weights=digest(path),max_abs=parity,sklearn=__version__))
    print(mode,total,parity,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
