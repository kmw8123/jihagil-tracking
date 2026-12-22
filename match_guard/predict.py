"""Create candidates before consulting any post-launch evaluation markers."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from field16 import prepare, model
from field16.prepare import cache
from . import sv, HERE, LOCAL, train, relative, longer, stamps


def version():
    return stamps('predict.py fit.json relative.py longer.py ../field16/prepare.py '
                  '../field16/model.py ../field16/sequence.py ../field16/survey.py')


def target(i):
    return LOCAL/('pred-'+cache.name(i))


def inputs(a):
    return tuple(a[k] for k in ('field', 'relative', 'heading', 'quality'))+(a['none'][:, 2],)


def produce(omit):
    with threadpool_limits(limits=1):
        net = train.load()
        ids = cache.REG if omit is None else sv.split(omit)[1]
        base = prepare.load(ids[0])['origin']
        samples, bank = model.build(omit, base)
        long = longer.build(omit, base)
        if set(samples) != set(sv.split(omit)[0]):
            raise ValueError('Unexpected survey')
        result = {}
        for i in ids:
            a = prepare.load(i)
            np.testing.assert_array_equal(a['origin'], base)
            args = inputs(a)
            d = relative.lookup(net, bank, *args)
            d['long_z'], d['long_p'] = longer.lookup(long, *args)
            cut = len(a['t'])//3
            early = tuple(u[:cut] for u in args)
            check = relative.lookup(net, bank, *early)
            check['long_z'], check['long_p'] = longer.lookup(long, *early)
            for name, value in d.items():
                np.testing.assert_allclose(value[:cut], check[name], rtol=0, atol=1.e-8)
            p = target(i)
            np.savez_compressed(p, atlas=bank.z, floor=bank.floor, **d)
            result[p.name] = sv.train.digest(p)
            print(i, len(a['t']), len(bank.z), len(long.z), flush=True)
        return result


def dataset(i):
    group = 'development' if i in sv.ALL else 'regression'
    meta = sv.train.jsonfile(LOCAL/(group+'.json'))
    p = target(i)
    if meta['source'] != version() or sv.train.digest(p) != meta['files'][p.name]:
        raise ValueError('Rebuild prediction cache')
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


def main(group):
    if group not in ('development', 'regression'):
        raise ValueError('Unknown group')
    if group == 'regression':
        from .select import checked
        checked()
    src = version()
    jobs = sv.ROUTES if group == 'development' else [None]
    files = {}
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        for result in pool.map(produce, jobs):
            files.update(result)
    if src != version():
        raise ValueError('Source changed')
    sv.train.dump(LOCAL/(group+'.json'), dict(source=src, files=files))


if __name__ == '__main__':
    main(sys.argv[1])
