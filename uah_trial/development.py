"""Three disjoint training-route folds. Prepare a private cache for engineering."""
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import numpy as np
from . import survey as sv
from .survey import LOCAL, HERE, train
from paired.score import evaluate, tables


def version():
    source = sv.port.version()['source']
    for k in ('survey.py','development.py','convert.py'):
        source['uah_trial/'+k] = train.digest(HERE/k)
    for k in ('history_rank/fit.json','history_rank/estimator.py','history_rank/train.py',
              'history_rank/ipin16_source.py'):
        source[k] = train.digest(HERE.parent/k)
    return dict(source=source, archive=sv.src.SHA256, weights=sv.port.WEIGHTS)


def file(pair):
    if pair not in sv.ALL:
        raise ValueError('Training folds only')
    return LOCAL/('survey-%d-%d.npz'%pair)


def features(w, obs):
    return {k: w[k] for k in ('t', 's', 'v', 'start', 'origin', 'gps', 'pressure')} | {
        mode+'_'+k: obs[mode][k] for mode in obs for k in ('z','score')}


def one(route):
    with sv.data() as archive, threadpool_limits(limits=1):
        bank = sv.fit(archive, route)
        models = sv.models()
        print('Reference complete', route, bank.info, flush=True)
        results = []
        for pair in sv.split(route)[1]:
            raw = archive.read(sv.member(pair))
            y = sv.port.release.parse(b'\n'.join(sv.port.LAUNCH.findall(raw)))['POSI']
            w = sv.inputs(bank, raw, y[0])
            out, obs = sv.prior(bank, w, models)
            payload = features(w, obs)
            np.savez(file(pair), **payload, reference=y, height=bank.g['height'],
                     **{'screen_'+k:a for k,a in out.items()})
            scores = {k:evaluate(w['t'], a, y, bank.g['origin']) for k,a in out.items()}
            print('Held path', pair, [tables(s)['pass5'] for s in scores.values()], flush=True)
            results.append((pair, train.digest(file(pair)), scores))
    return results, bank.info


def ready():
    cache = train.jsonfile(LOCAL/'training.json')
    if cache['version'] != version() or len(cache['files']) != 6:
        raise ValueError('Development source changed')
    return cache


def load(pair, meta):
    path = file(pair)
    if train.digest(path) != meta['files'][path.name]:
        raise ValueError('Changed fold')
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def main():
    src = version()
    sv.private(LOCAL)
    with ProcessPoolExecutor(max_workers=3) as pool:
        folds = list(pool.map(one, sv.ROUTES))
    files = {}
    records = {}
    for results, info in folds:
        for pair, digest, errors in results:
            files[file(pair).name] = digest
            records[pair] = errors
    if version()!=src or set(records)!=set(sv.ALL):
        raise ValueError('Source or partitions changed')
    scores = {k:tables(np.vstack([v[k] for v in records.values()])) for k in records[sv.ALL[0]]}
    if any(v['references'] != 314 for v in scores.values()):
        raise ValueError('Lost a training reference')
    report = dict(version=src, folds=[s for _,s in folds], scores=scores)
    train.dump(LOCAL/'training.json', dict(files=files, **report))
    train.dump(HERE/'development.json', report)
    for name, s in scores.items():
        print(name, s['floor_count'], s['pass3'], s['pass5'], s['p90_m'])


if __name__ == '__main__':
    main()
