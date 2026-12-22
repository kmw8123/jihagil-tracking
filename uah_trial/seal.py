"""Pin source, models, planned tests, data release and operating point before reading GT."""
import platform
import numpy as np
import scipy
import cv2
import sklearn
from threadpoolctl import threadpool_limits
from . import (survey as sv, development, validate, model, compare, release,
               anchors)

FILE = sv.HERE/'freeze.json'


def identity():
    raw = development.version()
    files = raw['source'].copy()
    modules = ('__init__ anchors calibration compare convert development forecast landings model '
               'odometry plan radio release run score seal signals survey tracker validate vertical')
    fixed = [sv.HERE/(k+'.py') for k in modules.split()]+[sv.HERE/k for k in (
        'SOURCE.md','PROTOCOL.md','development.json','validation.json','anchors.json')]
    for path in fixed:
        files[path.relative_to(sv.ROOT).as_posix()] = sv.train.digest(path)
    extras = ('history_rank/survey.py','history_rank/train.py','history_rank/estimator.py',
              'history_rank/fit.json','tracking/evaluate.py','paired/score.py',
              'recorder_channels/evaluate.py','floor_integral/transfer.py',
              'radio_shadow/streams.py','signal_sequence/history.py',
              'route_transfer/online.py','route_transfer/online_check.py',
              'step_vector/run.py','route_transfer/train.py','route_transfer/field.py')
    for k in extras:
        files[k] = sv.train.digest(sv.ROOT/k)
    return dict(source=files, archive=raw['archive'],grid=raw['weights'],
                rank=sv.train.digest(sv.ranker.FILE),primary=compare.PRIMARY,
                control=compare.CONTROL, methods=list(compare.METHODS),
                expected=sum(x[2]-1 for x in release.ASSIGNMENT.values()),
                dependencies=dict(python=platform.python_version(),numpy=np.__version__,
                                  scipy=scipy.__version__,cv2=cv2.__version__,sklearn=sklearn.__version__))


def check():
    doc = sv.train.jsonfile(FILE)
    if doc['identity']!=identity():
        raise ValueError('Source, weight or evaluation plan differs from precommit')
    return doc,sv.train.digest(FILE)


def main():
    if FILE.exists():
        print('Existing evaluation lock',check()[1])
        return
    expected = identity()
    if (sv.train.jsonfile(sv.HERE/'validation.json')['source']!=validate.version() or
        sv.train.jsonfile(sv.HERE/'development.json')['version']!=development.version() or
        sv.train.jsonfile(sv.HERE/'anchors.json')['version']!=anchors.version()):
        raise ValueError('Update development comparisons first')
    bank = model.train()
    summary = model.describe(bank)
    print('Final model',summary,flush=True)
    audit = model.audit(bank)
    if identity()!=expected or summary!=model.describe(bank):
        raise ValueError('Sources or fit changed')
    sv.train.dump(FILE,dict(identity=expected,model=summary,prefix=audit))
    print('Frozen', check()[1],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
