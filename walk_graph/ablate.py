"""Each view uses the same walk, floor, time, speed limit and confidence controller."""
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from . import retrain as r,calibrate as c,stamp,save,read,check

PAIRS=(('drawing','four'),('drawing','isolated'),('isolated','four_isolated'),('four','four_isolated'))


def version(mode):
    key=c.training(mode)
    return c.version(mode)|r.version(key)|stamp('ablate.py calibrated-'+mode+'.json wider-'+key+'.json')


def run(a,layers,models):
    x=r.quality.features(a,layers)['drawing']
    z=r.isolated(x)
    return {name:r.quality.display(a,model.predict(z if 'isolated' in name else x))
            for name,model in models.items()}


def main(mode):
    src=version(mode)
    key=c.training(mode)
    files=c.e.p.ready(mode)
    models=r.models(key)|dict(drawing=r.train.models(key)['drawing'])
    base=read('calibrated-'+mode)
    grade=c.e.Grade(mode)
    for s in c.e.p.sites(mode):
        layers=r.train.load(s) if mode!='external' else {}
        for i in range(c.e.p.count(s)):
            a=c.e.p.load(mode,s,i,files)
            raw=r.quality.inputs(a)
            out=run(raw,layers,models)
            n=len(a['t'])//2
            pre=run({k:v[:n] for k,v in raw.items()},layers,models)
            for k,v in out.items():
                np.testing.assert_allclose(v[:n],pre[k],atol=1.e-7,rtol=0.,equal_nan=True)
            grade.add(s,i,a,out|dict(prior=a['base']))
        print(mode,s,grade.walks,flush=True)
    report=grade.result(PAIRS)
    check(all(report['values'][k]==base['values'][k] for k in ('prior','drawing'))
          and src==version(mode) and c.e.p.ready(mode)==files,'Changed baseline')
    for key,d in report['values'].items():
        v=d['scores']
        print(mode,key,v['pass3'],v['pass5'],v['p90_m'],report['stats'][key]['reverse'],flush=True)
    save('comparison-'+mode,dict(source=src,**report))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
