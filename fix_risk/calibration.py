"""Post-score check of the development candidate classifier, never used for fitting."""
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer.evaluate import truth
from . import replay, train, experts, evidence, predict
from .train import timing, HERE, dump, digest


def main():
    files = predict.frozen()
    _,model = train.ready()
    stations,_ = timing.station_models()
    pending = {}
    for job in timing.pm.jobs():
        site,part,i = job
        if part!='validation':
            raise ValueError('Development only')
        w = replay.inputs(site,i)
        ev = timing.observe(job,'full',w['t'][0])
        fix,ex = experts.compute(ev,w['t'],stations,*timing.load_map(site))
        np.testing.assert_array_equal(fix,w['fix'])
        _,use,risk = evidence.decision(model,w['level'],w['active'],w['prior'],w['target'],fix,ex)
        path = predict.dest(site,i)
        if digest(path)!=files[path.name]:
            raise ValueError('Prediction mismatch')
        with np.load(path,allow_pickle=False) as f:
            origin=f['origin']
        pending[site,i]=(w['t'],w['level'],w['active'],fix,use,risk,origin)
    groups = {k:[] for k in train.YEARS}
    counts = {k:0 for k in train.YEARS}
    for (site,i),(t,level,v,fix,use,risk,origin) in pending.items():
        y = truth(site,i)
        j,bad,weights,n = train.labels(t,level,v,fix,use,y,origin)
        counts[site] += n
        if len(j):
            groups[site].append((bad,risk[j],weights))
    groups['pooled']=sum(groups.values(),[])
    metrics = {}
    for k,rows in groups.items():
        if not rows:
            continue
        y,p,w = train.combine(rows)
        if len(np.unique(y))==2:
            metrics[k]=train.summarize(y,p,w)
        else:
            metrics[k]=dict(examples=len(y),risk=float(y[0]),AUC=None)
    print('Development coverage',sum(counts.values()),metrics['pooled'],flush=True)
    source = {f:digest(HERE/f) for f in ('calibration.py','training.json','predictions.json')}
    dump(HERE/'calibration.json',dict(markers=counts,performance=metrics,source=source))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
