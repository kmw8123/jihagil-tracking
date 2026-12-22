"""Pilot mechanisms reproduced only on the grouped development walks."""
from concurrent.futures import ProcessPoolExecutor
from field16 import assessment
from . import pilot, inputs, stamps, HERE, policy
from .inputs import sv

KINDS = ('prior', 'axis', 'stride', 'open')
MODES = ('full','none')


def main():
    jobs = [(i,m,k) for k in KINDS for m in MODES for i in sv.ALL]
    with ProcessPoolExecutor(max_workers=3) as pool:
        views = dict(zip(jobs,pool.map(pilot.run,jobs),strict=True))
    labels = assessment.labels('development')
    data = {i:inputs.load(i) for i in sv.ALL}
    soft = policy.read('development')['tables']['soft']['modes']
    tables = {}
    for m in MODES:
        rows = []
        for i in sv.ALL:
            v = {'prior':data[i][m]}
            for k in KINDS:
                v['original_step' if k=='prior' else k] = views[i,m,k]
            rows.append((labels[i],v,data[i][m+'_age']))
        t = assessment.table(rows)
        if t['scores']['prior'] != soft[m]['scores']['prior']:
            raise ValueError('Different pilot score')
        tables[m] = t
        print(m,[(k,s['pass5'],s['changes_joint'],s['p90_m']) for k,s in t['scores'].items()])
    sv.train.dump(HERE/'ablation.json',dict(source=stamps('ablation.py pilot.py filter.py '
                  'motion.py surface.py development.json'),modes=tables))


if __name__=='__main__':
    main()
