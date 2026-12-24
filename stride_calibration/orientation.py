"""Post-hoc paired check of one-second heading only for the two Tyrex B walks."""
from hashlib import sha256
import json
import numpy as np

from carry_cap.records import tyrex_validation
from carry_vector import experiment as cv
from .fit import HERE,require,Split,fit,forecasts,weights
from .experiment import OUT,verify
from .metrics import rounded,launch,indices

OUTPUT = HERE/'orientation.json'


def source():
    return {key:sha256((HERE/key).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            for key in ('FOLLOWUP.md','orientation.py','aggregate.json','../carry_vector/experiment.py',
                        '../field_turn/inertial.py')}


def compare(z,p,unit):
    q = abs(p)*unit
    np.testing.assert_allclose(abs(p),abs(q),atol=1.e-9,rtol=0.)
    mobile = (abs(z)>=.5) & (abs(p)>1.e-8)
    def score(r):
        angle = np.angle((r*z.conjugate())[mobile],deg=True)
        return dict(vector_mae_m=rounded(abs(r-z).mean()),
                    angle_mae_deg=rounded(abs(angle).mean()))
    return dict(n=len(z),moving=int(mobile.sum()),size_mae_m=rounded(abs(abs(p)-abs(z)).mean()),
                original=score(p),projected=score(q))


def check(doc):
    primary = json.loads(OUT.read_text('utf8'))
    verify(primary)
    require(doc['source']==source() and set(doc['groups'])=={'hand_running','pocket_running'},
            'Changed heading sources')
    for mode,arms in doc['groups'].items():
        prior = primary['groups']['Tyrex'][mode]['windows']['2']
        require(set(arms)=={'ipin','joint'},'Missing distance arm')
        for key,v in arms.items():
            require(v['original']['vector_mae_m']==prior['models'][key]['vector_mae_m'] and
                    prior['vector_n']==v['n']>=v['moving']>0,'Not the locked control')


def main():
    before = source()
    primary = json.loads(OUT.read_text('utf8'))
    verify(primary)
    split = Split()
    frozen = weights()
    model,info = fit(frozen,split)
    require(primary['training']==info,'Retrained non-identical model')
    groups = {}
    for w in tyrex_validation():
        split.check(w,False)
        pred,axis,valid = forecasts(w.acc,w.gyro,frozen,model)
        end = min(len(axis)//2,int(min(w.acc[-1,0],w.gyro[-1,0])))
        axes = cv.project(w.acc,w.gyro,end)
        half = end//2
        early = cv.project(w.acc[w.acc[:,0]<=half],w.gyro[w.gyro[:,0]<=half],half)
        np.testing.assert_allclose(axes[:half],early,rtol=0.,atol=1.e-9)
        xy,ok,_ = w.grid()
        d = np.diff(xy[:,0]+1j*xy[:,1])
        first,phase = launch(d,ok,axis)
        j,_ = indices(ok,first,2)
        require(valid[j].all() and j.max()<2*end,'Missing paired heading')
        initial = d[first-2:first].sum()
        relative = cv.relative(axes,first//2-1)[0]
        course = relative[j[:,0]//2]*initial/abs(initial)
        groups[w.mode] = {name:compare(d[j].sum(1),(pred[name][j]*axis[j]).sum(1)*phase,course)
                          for name in ('ipin','joint')}
    doc = dict(source=before,groups=groups)
    check(doc)
    if OUTPUT.exists():
        require(json.loads(OUTPUT.read_text('utf8'))==doc,'Changed heading result')
    else:
        with OUTPUT.open('x',encoding='utf8',newline='\n') as dst:
            json.dump(doc,dst,allow_nan=False,indent=2)
            dst.write('\n')
    print('Verified fixed lengths, model and heading controls')


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
