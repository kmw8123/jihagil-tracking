"""Fit four per-fold models and cache anonymous observations outside the project."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from . import model,prepare
from .prepare import sv,HERE,LOCAL,cache

KINDS = ('field','shape')


def version():
    return {k:sv.train.digest(HERE/k) for k in ['model.py','sequence.py','survey.py','magnetic.py',
                                           'prepare.py','predict.py','../uah_trial/development.json']}


def file(i):
    return LOCAL/('hits-'+cache.name(i))


def generate(omit):
    with threadpool_limits(limits=1):
        ids = sv.split(omit)[1] if omit is not None else cache.REG
        records = {i:prepare.load(i) for i in ids}
        origin = records[ids[0]]['origin']
        samples,bank = model.build(omit,origin)
        data = {i:{} for i in ids}
        summary = dict(train=sorted({p[0] for p in samples}),atlas=len(bank.z))
        for kind in KINDS:
            net,info = model.fit(samples,kind=='shape')
            summary[kind] = info
            for i,a in records.items():
                np.testing.assert_array_equal(a['origin'],origin)
                levels = a['none'][:,2]
                for mode in ('full','sparse'):
                    np.testing.assert_array_equal(a[mode][:,2],levels)
                args = [a[k] for k in ('field','relative','heading','quality')]+[levels]
                z,p = model.query(*args,bank,net,kind=='shape')
                cut = min(len(p)//2,342)
                small = model.query(*(x[:cut] for x in args),bank,net,kind=='shape')
                for y,full in zip(small,(z,p),strict=True):
                    np.testing.assert_allclose(y,full[:cut],rtol=0,atol=1e-7)
                data[i].update({kind+'_z':z,kind+'_p':p})
            print(omit,kind,len(bank.z),info,flush=True)
        files = {}
        for i,d in data.items():
            np.savez(file(i),**d)
            files[file(i).name] = sv.train.digest(file(i))
        return files,summary


def load(i):
    meta = sv.train.jsonfile(LOCAL/'hits.json')
    p = file(i)
    if version()!=meta['source'] or meta['files'][p.name]!=sv.train.digest(p):
        raise ValueError('Changed observations')
    with np.load(p,allow_pickle=False) as f:
        return dict(f)


def main():
    src = version()
    files,folds = {},{}
    groups = (*sv.ROUTES,None)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group,(paths,info) in zip(groups,pool.map(generate,groups),strict=True):
            files.update(paths)
            folds[str(group)] = info
    if src!=version():
        raise ValueError('Changed code')
    sv.train.dump(LOCAL/'hits.json',dict(source=src,files=files))
    sv.train.dump(HERE/'fit.json',dict(source=src,folds=folds))


if __name__=='__main__':
    main()
