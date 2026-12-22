"""Post-hoc experiment on reversals when old and new estimates disagree."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns
import numpy as np
from field16 import assessment
from route_transfer.online import cap, dot
from . import fallback, compute, inputs, policy, HERE, stamps, MODES
from .inputs import sv


class Bridge:
    """Only weight changes are slowed. Preserve ordinary motion on either end."""
    def __init__(self, coef):
        self.coef = coef
        self.sensor = fallback.Evidence()
        self.last = self.before = self.after = None
        self.weight = 0.
        self.step = 0j
        self.raw = None

    def tick(self, base, grid, age, confidence, power, rise):
        if base[2] != grid[2]:
            raise ValueError('Different floor')
        a, b = complex(*base[:2]), complex(*grid[:2])
        stale, x = self.sensor.tick(age, a, b, confidence, power, rise)
        prefer = fallback.probability(x, self.coef)
        new = stale*fallback.clip((prefer-.30)/.40)
        target = a+new*(b-a)
        if self.last is None:
            self.before, self.after = a, b
            self.raw = self.last = a
        self.raw += cap(target-self.raw, 1.5)
        # A tiny radio break cannot cause a single large correction.
        change = new-self.weight
        limit = min(.12, .38/max(abs(b-a), 1.))
        self.weight += min(limit, max(-limit, change))
        centre = a+self.weight*(b-a)
        motion = (1.-self.weight)*(a-self.before)+self.weight*(b-self.after)
        if self.weight == 0 and abs(self.last-self.before) <= 1.e-8:
            self.step = a-self.last
            self.last = a
        else:
            move = motion+cap(.34*(centre-self.last-motion),.52)
            if dot(move,self.step) < -.5*abs(move)*abs(self.step) and abs(move) > .25:
                move = cap(move,.24)
            self.step = cap(move,1.5)
            self.last += self.step
        self.before,self.after = a,b
        return ((self.raw.real,self.raw.imag,base[2]), (self.last.real,self.last.imag,base[2]))


def worker(i):
    a = inputs.load(i)
    coef = np.array(policy.read('preference')['coefficients'])
    kind = policy.selected()['kind']
    result = {}
    for mode in MODES:
        series,(_,peaks) = compute.results('regression',kind,i,mode)
        base, grid = a[mode],series['grid']
        clock = a[mode+'_age']
        state = Bridge(coef)
        point = np.empty_like(base)
        smooth = np.empty_like(base)
        times = np.empty(len(base))
        for j, inputs_at_j in enumerate(zip(base,grid,clock,peaks,a['power'],a['rise'],strict=True)):
            start = perf_counter_ns()
            point[j],smooth[j] = state.tick(*inputs_at_j)
            times[j] = (perf_counter_ns()-start)/1.e6
        replay = fallback.render(a,mode,grid,peaks,coef)['gated']
        np.testing.assert_allclose(replay,point,atol=1.e-9,rtol=0.)
        result[mode] = dict(prior=base,gated=point,smooth=smooth),clock,times,float(abs(replay-point).max())
    return result


def main():
    src = stamps('returning.py preference.json fallback.json fallback.py choice.json')
    prior = policy.read('fallback')['modes']
    ids = compute.ids('regression')
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = dict(zip(ids,pool.map(worker,ids),strict=True))
    labels = assessment.labels('regression')
    results = {}
    times = []
    largest = 0.
    for m in MODES:
        rows = [(label,*runs[i][m][:2]) for i,label in labels.items()]
        results[m] = item = assessment.table(rows)
        for name in ('prior','gated'):
            if any(item[k][name]!=prior[m][k][name] for k in ('scores','screens')):
                raise ValueError('Different gate in replay')
        times.extend(runs[i][m][2] for i in ids)
        largest = max(largest, max(runs[i][m][3] for i in ids))
        print(m,[(k,s['pass3'],s['pass5'],s['median_m'],item['screens'][k]['reverse_1'])
                 for k,s in item['scores'].items()],flush=True)
    t = np.concatenate(times)
    print(len(t),np.percentile(t,[50,95,100]),flush=True)
    sv.train.dump(HERE/'returning.json', dict(source=src,modes=results,ticks=len(t),max_abs_m=largest,
                  p95_ms=round(float(np.percentile(t,95)),5)))


if __name__ == '__main__':
    main()
