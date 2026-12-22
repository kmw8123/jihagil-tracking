"""Development only. Each paired phone is excluded with its route."""
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import numpy as np
import cv2
from . import survey as sv, landings, run, compare, plan, calibration, anchors, development as dev


def version():
    names = ('development.json','anchors.json','tracker.py','odometry.py','calibration.py',
             'radio.py','signals.py','compare.py','run.py','plan.py','validate.py',
             'vertical.py','landings.py','PROTOCOL.md','anchors.py')
    return {k:sv.train.digest(sv.HERE/k) for k in names}


def fold(pair):
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        meta = dev.ready()
        a = dev.load(pair,meta)
        raw = calibration.load(pair)
        inertial = calibration.apply(raw,calibration.fit(pair[0]))
        events = anchors.load(pair)
        with sv.data() as z:
            diagram = plan.build(z,a['origin'])
            cores = landings.symbols(z, diagram, a['origin'], pair[0])
        base = {k[7:]:v for k,v in a.items() if k.startswith('screen_')}
        query = {k:a[k] for k in ('t','start','origin','s','pressure','gps','height')}
        out = run.replay(query,base,inertial,diagram,events,cores)
        print('Fold predicted', pair,len(cores),flush=True)
        return pair[0],pair[1],a['t'],a['origin'],out,a['reference']


def main():
    source = version()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(fold,sv.ALL))
    report = compare.grade(rows)
    if source!=version() or any(report['scores'][k]!=v for k,v in dev.ready()['scores'].items()):
        raise ValueError('Development control changed')
    sv.train.dump(sv.HERE/'validation.json',dict(source=source,**report))


if __name__ == '__main__':
    main()
