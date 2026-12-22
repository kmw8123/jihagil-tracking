"""Validate learned radio evidence with both phones of the query path withheld."""
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import numpy as np
from . import radio, signals, development as dev, survey as sv


def file(pair):
    sv.member(pair)
    return signals.FOLDER/('proposals-%d-%d.npz'%pair)


def version():
    return dict(components=signals.sig(), source={n:sv.train.digest(sv.HERE/n)
               for n in ('anchors.py','radio.py','development.json')})


def load(pair):
    index = sv.train.jsonfile(signals.FOLDER/'proposals.json')
    p = file(pair)
    if index['version']!=version() or index['files'][p.name]!=sv.train.digest(p):
        raise ValueError('Rebuild fold evidence')
    with np.load(p,allow_pickle=False) as raw:
        r = dict(raw)
        return {int(t):tuple(r[k][i] for k in ('z','floor','value','sim','age'))
                for i,t in enumerate(r['tick'])}


def analyze(entry, obs):
    t,y = entry['t'],entry['reference']
    a = sv.site17.xy(y,entry['origin'])
    actual = a[1:,0]+1j*a[1:,1]
    q = t.searchsorted(y[1:,0],side='right')-1
    matched = np.zeros((len(q),4),int)
    axis = np.array(list(obs))
    for i,k in enumerate(q):
        j = axis.searchsorted(k,side='right')-1
        if j<0 or k-axis[j]>20:
            continue
        pos,level,pr,sim,age = obs[axis[j]]
        d = abs(pos-actual[i])
        good = (d<=5.) & (level==y[i+1,3])
        matched[i] = 1,good[sim.argmax()],good[pr.argmax()],good.any()
    return matched.sum(0)


def work(route):
    with threadpool_limits(limits=1):
        meta = dev.ready()
        files, totals = {}, np.zeros(4,int)
        model = None
        for pair in sv.split(route)[1]:
            a = dev.load(pair,meta)
            b = signals.load(pair)
            np.testing.assert_array_equal(a['t'],b['t'])
            if model is None:
                model = radio.fit(a['origin'],route)
            obs = radio.observe(model,b)
            np.savez(file(pair),tick=list(obs),**dict(zip(('z','floor','value','sim','age'),
                     map(np.asarray,zip(*obs.values(),strict=True)),strict=True)))
            files[file(pair).name] = sv.train.digest(file(pair))
            totals += analyze(a, obs)
        print(route, model.count, len(model.x), totals, flush=True)
        return files, dict(pairs=model.count, atlas=len(model.x), recent=totals.tolist())


if __name__=='__main__':
    sig = version()
    files, counts = {}, []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for item,row in pool.map(work,sv.ROUTES):
            files.update(item)
            counts.append(row)
    if sig!=version():
        raise ValueError('Sources changed')
    sv.train.dump(signals.FOLDER/'proposals.json',dict(version=sig, files=files))
    sv.train.dump(sv.HERE/'anchors.json',dict(version=sig,folds=counts))
