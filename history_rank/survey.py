"""Make training-only correction histories with held-route maps and held-site grid models."""
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor
from route_transfer import train as rt, infer, online_check
from radio_shadow.streams import digest, dump, jsonfile
from magnetic_visits.locate import clean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = Path(os.environ.get('LOCALAPPDATA', Path.home()/'.cache'))/'Jihagil'/'history-rank01'
MODES = ('research', 'phone')
SITES = tuple(rt.p.YEARS)


def code(*names):
    return {k: digest(ROOT/k) for k in names}


def version():
    return code('history_rank/PLAN.md','history_rank/survey.py','route_transfer/train.py',
                'route_transfer/infer.py','route_transfer/online.py','route_transfer/online_check.py',
                'route_transfer/field.py','sequence_match/samples.py','magnetic_visits/locate.py',
                'signal_sequence/history.py','signal_sequence/prepare.py','wall_field/control.py',
                'corridor_bank/crossfit.py','aihub71420/advantage_data.py')


def inputs():
    files = rt.p.ready()
    ctl = rt.p.c.load('control')
    if ctl['source'] != rt.p.c.source():
        raise ValueError('Changed controls')
    h = hashlib.sha256()
    for site in SITES:
        for i in range(rt.p.N[site]):
            job = site, 'train', i
            h.update(files[rt.p.path(job).name].encode())
            h.update(ctl['files'][rt.p.c.file(job).name].encode())
    return files, ctl['files'], h.hexdigest()


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if OUT.is_symlink() or OUT.resolve().is_relative_to(ROOT):
        raise ValueError('Training histories must stay outside the repository')


def file(site, i):
    if site not in SITES or not 0 <= i < rt.p.N[site]:
        raise ValueError('Only training examples')
    return OUT/f'{site}-train-{i}.npz'


def load(site, i, files):
    path = file(site, i)
    if digest(path) != files[path.name]:
        raise ValueError('History changed')
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def ready():
    meta = jsonfile(OUT/'index.json')
    if meta['source'] != version() or meta['training'] != inputs()[2] or len(meta['files']) != 311:
        raise ValueError('Changed history cache')
    return meta


def collect(site):
    data, counts = rt.worker(site)
    np.savez(OUT/f'{site}-fit.npz', **{f'{k}{j}': v for k, arr in data.items()
                                     for j, v in enumerate(arr)})
    return site, digest(OUT/f'{site}-fit.npz'), counts['route_joint']['marks']


def calibrate(held, hashes):
    # No pair from this building supplies supervision for its grid scores.
    fits, stats = {}, {}
    for mode in rt.MODES:
        arrays = [[] for _ in range(3)]
        for other in SITES:
            if held == other:
                continue
            p = OUT/f'{other}-fit.npz'
            if digest(p) != hashes[other]:
                raise ValueError('Unexpected examples')
            with np.load(p, allow_pickle=False) as d:
                for j, buf in enumerate(arrays):
                    buf.append(d[f'{mode}{j}'])
        x, y, w = [np.concatenate(a) for a in arrays]
        fits[mode] = HistGradientBoostingRegressor(
            random_state=714338, max_iter=100, learning_rate=.08, max_leaf_nodes=18,
            l2_regularization=4., min_samples_leaf=55, early_stopping=False
        ).fit(x, y, sample_weight=w/w.mean())
        stats[mode] = len(x)
    return fits, stats


def stream(w, screen, atlas, fit, mode):
    tag = mode == 'research'
    query = infer.truncate(w, len(w['t'])) if tag else clean(w)
    if {'mark','v','f','z'} & set(query) or (not tag and len(query['time'])):
        raise ValueError('Invalid query channels')
    ranks = infer.rank(query, w['v'], screen[:, 2], atlas, fit, tag)
    view, _ = online_check.replay(mode, screen, w['v'], ranks)
    return {mode+'_'+key: data for key, data in (('s', screen), ('view', view),
                                                 ('z', ranks['z']), ('q', ranks['score']))}


def process(job):
    site, hashes = job
    with threadpool_limits(limits=1):
        fit, sizes = calibrate(site, hashes)
        files, controls, _ = inputs()
        rows = rt.p.train(site, files)
        markers = [r['mark'] for r in rows]
        histories = {}
        counts = Counter()
        seen = set()
        for fold, ref, query in rt.split.split_indices(markers):
            if set(query) & seen or set(query) & set(ref) or len(ref)+len(query) != len(rows):
                raise ValueError('Invalid split')
            seen.update(query)
            atlas = rt.field.build([rows[i] for i in ref])
            for idx in query:
                i = int(idx)
                w = rows[i]
                prior = rt.p.c.inputs((site,'train',i), controls)
                for k in ('v','t'):
                    np.testing.assert_array_equal(prior[k], w[k])
                history = dict(t=w['t'], v=w['v'], fold=fold)
                for mode, key in zip(MODES, ('on','off'), strict=True):
                    history.update(stream(w, prior[key], atlas, fit, mode))
                dest = file(site, i)
                np.savez(dest, **history)
                histories[dest.name] = digest(dest)
                counts.update(walks=1, frames=len(w['t']), fixes=len(w['mark'])-1)
        if seen != set(range(len(rows))):
            raise ValueError('Incomplete walk split')
        print('Histories', site, counts, flush=True)
        return site, histories, dict(calibration=sizes, **counts)


def main():
    prepare()
    src = version()
    fingerprint = inputs()[2]
    hashes, paths, sites = {}, {}, {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        count = 0
        for site, digest0, n in pool.map(collect, SITES):
            hashes[site] = digest0
            count += n
        if count != 4032:
            raise ValueError('Unexpected number of training labels')
        for site, files, summary in pool.map(process, [(site,hashes) for site in SITES]):
            paths.update(files)
            sites[site] = summary
    if src != version() or fingerprint != inputs()[2] or len(paths) != 311:
        raise ValueError('Rebuild changed inputs')
    meta = dict(source=src, training=fingerprint, sites=sites)
    dump(OUT/'index.json', dict(files=paths, **meta))
    dump(HERE/'survey.json', meta)


if __name__ == '__main__':
    main()
