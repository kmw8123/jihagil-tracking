"""Build only development retrieval packets in a private, separate cache."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from signal_match import score
from signal_sequence import predict
from sequence_match import align, collect as c, samples
from sequence_match.collect import p
from . import transfer

HERE = Path(__file__).resolve().parent
OUT = p.ROOT / 'sequence-junction'


def source():
    return dict(inputs=c.version(), label=p.hashfile(Path(score.__file__)),
                truncate=p.hashfile(Path(predict.__file__)),
                **{f: p.hashfile(HERE / f) for f in ('PLAN.md', 'collect.py', 'transfer.py')})


def path(job):
    if job not in p.pm.jobs():
        raise ValueError('Only development retrieval is permitted')
    return OUT / f'{job[0]}-{job[2]}.npz'


def worker(year):
    with threadpool_limits(limits=1):
        return run(year)


def run(year):
    files = p.ready()
    ctrl = p.c.load('control')['files']
    base = c.ready()
    rows = p.train(year, files)
    keys, banks = align.build(rows, np.arange(len(rows)))
    joins = transfer.build(rows, banks)
    off = {f: None for f in banks}
    stats = Counter(shared=sum(len(a['starts']) for a in joins.values() if a is not None))
    cache = {}
    for job in p.pm.jobs():
        if job[0] != year:
            continue
        w = p.load(job, files)
        d = p.c.inputs(job, ctrl)
        np.testing.assert_array_equal(d['full'][:, 2], d['fast'][:, 2])
        np.testing.assert_array_equal(w['v'], d['v'])
        f = d['full'][:, 2]
        v = w['v'][p.c.MODES.index('full')]
        np.testing.assert_array_equal(v, w['v'][p.c.MODES.index('fast')])
        q = samples.sequence(w, v, f, keys, 'full')
        old = c.load(job, 'full', base)
        replay, _ = transfer.search(q, banks, off)
        for k, val in old.items():
            np.testing.assert_array_equal(val, replay[k])
        r, counts = transfer.search(q, banks, joins)
        n = min(len(v) // 2, 113)
        prefix = samples.sequence(predict.truncate(w, n), v[:n], f[:n], keys, 'full')
        check, _ = transfer.search(prefix, banks, joins)
        for k, val in check.items():
            np.testing.assert_allclose(val, r[k][:len(val)], atol=1.e-6, rtol=0)
        loc = path(job)
        np.savez(loc, **r)
        cache[loc.name] = p.hashfile(loc)
        stats.update(counts)
        stats.update(bins=len(q['tick']), checks=1,
                     different=int(np.any(old['z'] != r['z'], axis=1).sum()))
    print(year, 'retrievals', len(cache), flush=True)
    return cache, stats


def ready():
    info = json.loads((OUT / 'manifest.json').read_text('utf8'))
    names = {path(j).name for j in p.pm.jobs()}
    if (info['source'] != source() or len(names) != 63 or info['counts']['checks'] != 63
            or set(info['files']) != names):
        raise ValueError('Incomplete junction cache')
    return info


def main():
    info = dict(source=source(), counts=Counter(), files={})
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        for files, counts in ex.map(worker, ('2022', '2025', '2019', '2020', '2018')):
            info['files'].update(files)
            info['counts'].update(counts)
    if info['source'] != source() or len(info['files']) != 63:
        raise ValueError('Inputs changed')
    (OUT / 'manifest.json').write_text(json.dumps(info, indent=2), 'utf8')
    print('retrieval complete', ready()['counts'])


if __name__ == '__main__':
    main()
