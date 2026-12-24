"""One line per walk and schedule, with only a clock and receipt flags in the pipe."""
from contextlib import contextmanager
import json
import os
import subprocess
import numpy as np
from . import HERE,SITES,check,read,save,stamp
from .receiver import signals

MODES = ('none','sparse','full')
FIELDS = ('age','recent','count','trust','scale')


def version():
    return stamp('__init__.py receiver.py receiver.mjs compare.mjs parity.py '
                 '../reception_path/__init__.py ../reception_path/replay.py ../reception_path/screens.json')


@contextmanager
def bridge():
    env = dict(os.environ,NODE_DISABLE_COMPILE_CACHE='1')
    env.pop('NODE_OPTIONS',None)
    with subprocess.Popen(['node',str(HERE/'compare.mjs')],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                          text=True,encoding='utf8',env=env) as child:
        def send(t,pulse):
            frames = [[float(s),bool(w),bool(b)] for s,(w,b) in zip(t,pulse,strict=True)]
            child.stdin.write(json.dumps(frames,separators=(',',':'),allow_nan=False)+'\n')
            child.stdin.flush()
            response = child.stdout.readline()
            check(response and response.endswith('\n'),'Missing JS response')
            return json.loads(response)
        try:
            yield send
        finally:
            child.stdin.close()
        check(child.wait(timeout=30)==0,'JS comparison failed')


def empty():
    return dict(walks=0,ticks=0,received=0,different_ticks=0,
                different=dict.fromkeys(FIELDS,0),max_abs=dict.fromkeys(FIELDS,0.))


def compare(stats,t,pulse,send):
    expected = signals(t,pulse)
    response = send(t,pulse)
    check(set(expected)==set(FIELDS) and isinstance(response,list) and len(response)==len(t),
          'Unexpected response length or fields')
    check(all(isinstance(row,dict) and row.keys()==expected.keys()
              and all(type(v) in (float,int) for v in row.values()) for row in response),
          'Unexpected response type')
    actual = np.array([[row[k] for k in FIELDS] for row in response],float)
    delta = np.abs(actual-np.column_stack([expected[k] for k in FIELDS]))
    check(np.isfinite(delta).all(),'Nonfinite response')
    stats['walks'] += 1
    stats['ticks'] += len(t)
    stats['received'] += int(pulse.any(1).sum())
    stats['different_ticks'] += int(np.count_nonzero(delta.any(1)))
    for j,key in enumerate(FIELDS):
        stats['different'][key] += int(np.count_nonzero(delta[:,j]))
        stats['max_abs'][key] = max(stats['max_abs'][key],float(delta[:,j].max()))


def verify(report):
    check(report['source']==version() and set(report['modes'])==set(MODES),'Different sources')
    ref = read('../reception_path/screens')['total']
    check((ref['walks'],ref['ticks'])==(63,56533) and report['buildings']==len(SITES)==5,
          'Unexpected development size')
    for mode in MODES:
        expected = empty()
        expected.update(walks=ref['walks'],ticks=ref['ticks'],received=ref.get(mode+'_rx',0))
        check(report['modes'][mode]==expected,'Different counts or values for '+mode)


def main():
    from reception_path import replay
    src = version()
    index = replay.ready()
    check(tuple(replay.MODES)==MODES and tuple(replay.SITES)==tuple(SITES)
          and len(index)==63,'Development only')
    groups = {mode:empty() for mode in MODES}
    with bridge() as send:
        for site in SITES:
            for i in range(replay.infer.rec.N[site]):
                d = replay.load(site,i,index)
                for mode in MODES:
                    compare(groups[mode],d['t'],d[mode+'_pulse'],send)
                del d
    check(replay.ready()==index and version()==src,'Inputs changed')
    report = dict(source=src,buildings=len(SITES),modes=groups)
    for mode,tally in groups.items():
        print(mode,tally,flush=True)
    save('parity',report)
    verify(report)


if __name__=='__main__':
    main()
