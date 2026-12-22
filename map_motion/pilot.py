"""Development-only measurements for probability transport choices."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from field16 import assessment
from . import filter as model, inputs, motion, surface
from .inputs import sv


def ticks(a, mode):
    return zip(a['floor'], a['heading'], a['velocity'], a['turn'], a['rise'], a['gps'],
               a['mag'], a['power'], a['wifi'],
               a['support']*(a[mode+'_age'][:, None] == 0), a[mode], strict=True)


def run(job):
    i, mode, kind = job
    cv2.setNumThreads(1)
    if i not in sv.ALL:
        raise ValueError('No testing in pilot')
    a = inputs.load(i)
    plane = model.Plane(surface.surface(a), a['launch'].item(), motion.coefficients(i), kind)
    display = model.Display()
    out = []
    for tick in ticks(a, mode):
        pos, conf, step = plane.tick(*tick)
        out.append(display.tick(pos[0], step, tick[0]))
    return np.array(out)


def pilot(kinds, modes):
    jobs = [(i, m, k) for k in kinds for m in modes for i in sv.ALL]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = pool.map(run, jobs)
        labels = assessment.labels('development')
        views = {(i, m):{'control':inputs.load(i)[m]} for m in modes for i in sv.ALL}
        for (i, mode, kind), result in zip(jobs, results, strict=True):
            views[i,mode][kind] = result
            if i == sv.ALL[-1]:
                rows = [(labels[j], views[j, mode], inputs.load(j)[mode+'_age']) for j in sv.ALL]
                t = assessment.table(rows, base='control')
                print(mode, kind, t['scores'][kind], t['screens'][kind], flush=True)
                print({k:(v['before'],v['after']) for k,v in t['paired'][kind].items()}, flush=True)


if __name__ == '__main__':
    pilot(sys.argv[1].split(','), sys.argv[2].split(','))
