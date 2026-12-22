"""Field memory ablations under the same received signals and display clock."""
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from uah_trial import plan
from outage import replay
from . import assessment,fusion,prepare,predict,memory
from .prepare import sv,HERE


def version():
    return {k:sv.train.digest(HERE/k) for k in ('walk.py','memory.py','results.json')}


def worker(i):
    with threadpool_limits(limits=1):
        cv2.setNumThreads(1)
        a,d = prepare.load(i),predict.load(i)
        with sv.data() as z:
            diagram = plan.build(z,a['origin'])
        levels,v = a['none'][:,2],a['velocity']
        out = {mode:dict(prior=a[mode]) for mode in replay.MODES}
        cut = len(v)//2
        for name,kind,enabled in [('shape','shape',True),('field','field',False),
                                  ('plan','field',True),('smooth',None,False)]:
            if kind:
                z,p = d[kind+'_z'],d[kind+'_p']
                penalty = fusion.costs(diagram,z,p,levels,v) if enabled else np.zeros_like(p)
                peaks = memory.clusters(z,p,penalty)
                anchors = memory.consensus(*peaks,levels,v)
                small = memory.clusters(z[:cut],p[:cut],penalty[:cut])
                sample = memory.consensus(*small,levels[:cut],v[:cut])
                for source,prefix in zip(anchors,sample,strict=True):
                    np.testing.assert_allclose(prefix,source[:cut],atol=1e-8,rtol=0)
            else:
                anchors = np.zeros_like(v),np.zeros(len(v))
            for mode in replay.MODES:
                args = (a[mode],a[mode+'_age'],v,*anchors)
                view = memory.render(*args)
                np.testing.assert_array_equal(memory.render(*(x[:cut] for x in args)),view[:cut])
                out[mode][name] = view
        return out


def main():
    src = version()
    with ProcessPoolExecutor(max_workers=4) as pool:
        outputs = dict(zip(prepare.ALL,pool.map(worker,prepare.ALL),strict=True))
    result = {}
    for group in ('development','regression'):
        labels = assessment.labels(group)
        a = {i:prepare.load(i) for i in labels}
        result[group] = {mode:assessment.checked(group,mode,[(row,outputs[i][mode],a[i][mode+'_age'])
                         for i,row in labels.items()]) for mode in replay.MODES}
    if version()!=src:
        raise ValueError('Recompute field ablations')
    sv.train.dump(HERE/'memory.json',dict(source=src,**result))


if __name__=='__main__':
    main()
