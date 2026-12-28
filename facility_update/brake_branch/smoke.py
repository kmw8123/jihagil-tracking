"""Contract test with real app gate decisions and fully fictitious sensor input."""
from math import exp
import json
from subprocess import run

from ..lift_imu_evidence.detector import Bin
from .online import Reserve
from .run import HERE, play, store


def synthetic(sign,braking=True):
    bins=[]
    for i in range(36):
        height = sign*min(4.,max(0.,(i-11)*.40))
        pulse = sign*(1 if i in (12,13) else -1 if braking and i in (20,21) else 0)
        bins.append(Bin(9.81+pulse*.70,.08,.05,1000.*exp(-height/8434.5)))
    return [(((i+1)*.5,'moving',.20,0.,False,0),bins[2*i:2*i+2]) for i in range(len(bins)//2)]


def simulate(frames,permits):
    tracker = Reserve()
    return [tracker.step(frame,bins,permits[i]) for i,(frame,bins) in enumerate(frames)]


def evaluate():
    cases = json.loads(run(['node','--v8-pool-size=1',str(HERE/'fixtures.mjs')],
                           stdout=-1,check=True).stdout)
    totals = dict(probes=len(cases), budgetHeld=0, otherHeld=0, eligible=0,
                  paired=0, changed=0, wrongIdentity=0, noMapChanged=0,
                  withdrawalChanged=0, missedBrakeChanged=0)
    for case in cases:
        d,hints = case['sign'],case['permits']
        frames = synthetic(d)
        valid = [hints]*len(frames)
        results = simulate(frames,valid)
        paired = [q for q in results if q.brake]
        eligible = case['status']=='open'
        totals['budgetHeld']+=int(case['status']=='budget')
        totals['otherHeld']+=int(case['status']=='other')
        totals['eligible']+=int(eligible)
        totals['paired']+=int(bool(paired))
        totals['wrongIdentity']+=int(any(json.loads(q.paired_token)[1]!='registered'
                                         or q.brake!=d for q in paired))
        changed = lambda rows: int(any(q.walk!=q.candidate for q in rows))
        totals['changed']+=changed(results)
        totals['noMapChanged']+=changed(simulate(frames,[{}]*len(frames)))
        totals['withdrawalChanged']+=changed(simulate(frames,valid[:9]+[{}]+valid[10:]))
        totals['missedBrakeChanged']+=changed(simulate(synthetic(d,False),valid))
    for key in ('wrongIdentity','noMapChanged','withdrawalChanged','missedBrakeChanged'):
        if totals[key]:
            raise AssertionError(key)
    if not totals['eligible']==totals['paired']==totals['changed']:
        raise AssertionError('Contract mismatch')
    files = {k:play.digest(HERE/k) for k in
             ('fixtures.mjs','gate.mjs','model.py','online.py','smoke.py','scan.json')}
    return dict(developmentOnly=True, syntheticSensors=True, fieldValidation=False,
                results=totals,files=files)


if __name__=='__main__':
    report = evaluate()
    store('smoke.json',report)
    print(report['results'])
