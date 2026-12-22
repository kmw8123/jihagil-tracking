"""Train the exploratory fallback on cross-fitted development predictions only."""
import sys
import numpy as np
from field16 import assessment
from uah_trial import compare
from . import inputs, policy, fallback, compute, MODES, stamps, HERE
from .inputs import sv

TRAIN = MODES[:3]


def version():
    return stamps('compare.py fallback.py FALLBACK.md choice.json development.json '
                  'regression.json ../field16/assessment.py')


def fit():
    choice = policy.selected()
    labels = assessment.labels('development')
    xs, ys = [], []
    for i in sv.ALL:
        a = inputs.load(i)
        _,_,t,origin,y = labels[i]
        j = t.searchsorted(y[1:,0],side='right')-1
        if (j < 0).any() or (y[1:,0]-t[j] > .501).any():
            raise ValueError('Invalid timing')
        for mode in TRAIN:
            views, (_, p) = compute.results('development', choice['kind'], i, mode)
            grid = views['grid']
            _, x = fallback.features(a, mode, grid, p)
            old, new = [compare.success(compare.evaluate(t,v,y,origin)).astype(int) for v in (a[mode],grid)]
            xs.append(x[j])
            ys.append(new-old)
    x,y = np.vstack(xs),np.concatenate(ys)
    coef = fallback.fit(x,y)
    report = dict(source=version(),train=TRAIN, markers=len(y)//len(TRAIN),
                  previous=int((y == -1).sum()), neutral=int((y == 0).sum()), grid=int((y == 1).sum()),
                  coefficients=coef.tolist())
    print('Fitted',report['markers'],report['previous'],report['grid'],flush=True)
    sv.train.dump(HERE/'preference.json',report)


def run():
    kind = policy.selected()['kind']
    info = policy.read('preference')
    if info['source'] != version():
        raise ValueError('Refit fallback model')
    coef = np.array(info['coefficients'])
    cases = {}
    for i in compute.ids('regression'):
        a = inputs.load(i)
        for mode in MODES:
            grids,(_,p) = compute.results('regression',kind,i,mode)
            grid = grids['grid']
            views = fallback.render(a,mode,grid,p,coef)
            cut = len(grid)//2
            first = {k:a[k][:cut] for k in (mode,mode+'_age','power','rise')}
            initial = fallback.render(first,mode,grid[:cut],p[:cut],coef)
            for k, v in views.items():
                np.testing.assert_allclose(v[:cut], initial[k], atol=1.e-10,rtol=0.)
            cases[i,mode] = dict(prior=a[mode],**views),a[mode+'_age']
    labels = assessment.labels('regression')
    reference = policy.read('regression')['tables'][kind]['modes']
    reports = {}
    for mode in MODES:
        report = assessment.table([(label, *cases[i,mode]) for i,label in labels.items()])
        for key in ('scores','screens'):
            if report[key]['prior'] != reference[mode][key]['prior']:
                raise ValueError('Different control')
        print(mode,[(k,s['pass3'],s['pass5'],s['p90_m'],report['screens'][k]['reverse_1'])
                    for k,s in report['scores'].items()],flush=True)
        reports[mode] = report
    sv.train.dump(HERE/'fallback.json',dict(source=version() | stamps('preference.json'),
                  primary='gated',modes=reports))


if __name__ == '__main__':
    {'fit': fit, 'test':run}[sys.argv[1]]()
