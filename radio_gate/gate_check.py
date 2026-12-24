"""Compare the two implementations with forecasts only, over a local JSON pipe."""
from base64 import b64decode
from collections import Counter
from contextlib import contextmanager
import json
import os
import subprocess
import numpy as np

from future_risk import trees
from . import HERE, SITES, check, read, save, stamp, model

INPUT = ('t','v','base','target','score','pulse')
MODES = ('common','sparse','full')
FIELDS = ('point','screen','gain','weight','enabled','accepted','stable','begin','age','scale')
ATOL = {'point':1.e-6,'screen':1.e-6,'gain':1.e-10,'weight':1.e-12,
        'scale':1.e-12,'age':0.,'features':1.e-6}


def version():
    files = ('__init__.py model.py receiver.py receiver.mjs gate.mjs gate_compare.mjs '
             'gate_check.py weights.json fit.json prepare.py ../magnetic_path/steady.py '
             '../route_transfer/online.py ../future_risk/trees.py')
    return stamp(files+' '+' '.join('inputs-'+mode+'.json' for mode in MODES))


def packet(w):
    def point(p):
        return p.tolist() if np.isfinite(p).all() else None
    def pair(z):
        return [float(z.real),float(z.imag)] if np.isfinite(z) else None
    return [[float(t),pair(v),point(base),pair(target),float(score) if np.isfinite(score) else None,
             pulse.tolist()] for t,v,base,target,score,pulse in zip(*(w[k] for k in INPUT),strict=True)]


@contextmanager
def pipe(doc):
    env = dict(os.environ,NODE_DISABLE_COMPILE_CACHE='1')
    env.pop('NODE_OPTIONS',None)
    with subprocess.Popen(['node',str(HERE/'gate_compare.mjs')],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,
                          encoding='utf8',env=env) as process:
        def exchange(data):
            process.stdin.write(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
            process.stdin.flush()
            answer = process.stdout.readline()
            check(answer.endswith('\n'),'Missing JS output')
            return answer
        try:
            check(exchange(doc)=='ready\n','Model was not loaded')
            yield lambda w:json.loads(exchange(packet(w)))
        finally:
            process.stdin.close()
        check(process.wait(timeout=30)==0,'Bridge exited with error')


def synthetic():
    """Include missing fixes, gaps, stationary intervals and changes of level."""
    rng = np.random.default_rng(714911)
    n = 401
    i = np.arange(n)
    t = .5*i+4.75
    t[120:] += .0000005
    t[160:] += 3.
    t[300:] -= .15
    v = .34+.15*rng.normal(size=n)+.18j*rng.normal(size=n)
    pos = np.cumsum(v+.08*rng.normal(size=n))
    pos[90:110] = pos[89]
    pos[262:] += 8.-2j
    level = (i//65)%3
    base = np.column_stack((pos.real,pos.imag,level))
    base[[0,78,79,202,314]] = np.nan
    score = np.where(i%17<12,.18,.02)
    target = pos+(.9+1.7j)*np.sin(i/15.)
    target[::25] += 8j
    target[::23] = np.nan
    score[::23] = -np.inf
    pulse = np.column_stack(((i%57)==0, (i%133)<5))
    return dict(t=t,v=v,base=base,target=target,score=score,pulse=pulse)


def reference(w,doc):
    d = model.design(*(w[k] for k in INPUT))
    gain = trees.predict(doc['model'],d['x'])
    weight = model.accept(d,gain,doc['threshold'])
    return dict(point=model.blend(d,weight),screen=d['screen'],gain=gain,weight=weight,
                accepted=(gain>doc['threshold']) & (doc['threshold']!=model.HOLD),
                enabled=weight>0,stable=d['x'][:,7].astype(bool),begin=d['begin'],
                age=d['age'],scale=d['scale'],features=d['x'])


def unpack(reply,n):
    rows = reply['rows']
    check(len(rows)==n and all(len(row)==len(FIELDS) for row in rows),'Missing JS tick')
    out = {}
    for key,col in zip(FIELDS,zip(*rows,strict=True),strict=True):
        if key in ('point','screen'):
            check(all(p is None or (len(p)==3 and np.isfinite(p).all()) for p in col),
                  'Malformed output position')
            out[key] = np.asarray([[np.nan]*3 if p is None else p for p in col],float)
        else:
            out[key] = np.asarray(col)
            check(np.isfinite(out[key]).all(),'Nonfinite output')
            if key in ('accepted','enabled','stable'):
                check(out[key].dtype==bool,'Not a decision')
    out['features'] = np.frombuffer(b64decode(reply['features'],validate=True),
                                     dtype='<f4').reshape(n,model.WIDTH)
    check(np.isfinite(out['features']).all(),'Nonfinite input features')
    return out


def compare(w,expected,actual):
    n = len(w['t'])
    counts = Counter(walks=1,ticks=n,received=int(w['pulse'].any(1).sum()),
                     missing=int((~np.isfinite(w['base']).all(1)).sum()),
                     enabled=int(expected['enabled'].sum()),js_enabled=int(actual['enabled'].sum()),
                     accepted=int(expected['accepted'].sum()),stable=int(expected['stable'].sum()))
    peaks = {}
    columns = Counter()
    for name,x in expected.items():
        y = actual[name]
        check(y.shape==x.shape,'Changed output dimensions')
        if name in ('screen','point'):
            valid = np.isfinite(x).all(1)
            got = np.isfinite(y).all(1)
            mask = valid & got
            counts[name+'_availability_diff'] = int((valid!=got).sum())
            counts[name+'_floor_diff'] = int((x[mask,2]!=y[mask,2]).sum())
            delta = np.linalg.norm(x[mask,:2]-y[mask,:2],axis=1)
        elif name in ATOL:
            delta = np.abs(x-y)
        else:
            counts[name+'_diff'] = int((x!=y).sum())
            continue
        peaks[name] = float(delta.max(initial=0.))
        counts[name+'_nonzero'] = int(np.count_nonzero(delta))
        counts[name+'_diff'] = int(np.count_nonzero(delta>ATOL[name]))
        if name=='features':
            for j in np.flatnonzero((delta>0).any(0)):
                columns[str(j)] = int(np.count_nonzero(delta[:,j]))
    return counts,peaks,columns


def run(rows,doc,send):
    totals,maximum,columns = Counter(),{},Counter()
    for w in rows:
        expected = reference(w,doc)
        actual = unpack(send(w),len(w['t']))
        counts,peaks,c = compare(w,expected,actual)
        totals.update(counts)
        columns.update(c)
        for key,value in peaks.items():
            maximum[key] = max(maximum.get(key,0.),value)
    return dict(counts=dict(totals),max_abs=maximum,feature_nonzero=dict(columns))


def walks(mode):
    from . import prepare
    check(mode in MODES,'Unknown input schedule')
    ids = set()
    for site,i,entry in prepare.walks(mode):
        check(site in SITES and (site,i) not in ids and set(entry)==set(INPUT)|{'origin'},
              'Unexpected development record')
        ids.add((site,i))
        yield {k:entry[k] for k in INPUT}
    check(len(ids)==63 and {s for s,_ in ids}==set(SITES),'Missing walks')


def verify(report):
    check(report['source']==version() and report['tolerance']==ATOL and
          report['threshold']==read('weights')['threshold'],'Changed implementation')
    check(set(report['cases'])==set(MODES)|{'synthetic'},'Missing conditions')
    for mode,data in report['cases'].items():
        c = data['counts']
        if mode=='synthetic':
            check(c['walks']==1 and c['ticks']==401 and c['missing']==5,'Incomplete synthetic run')
        else:
            ref = read('inputs-'+mode)['counts']
            check(all(c[k]==ref[k] for k in ('walks','ticks','received')) and
                  (c['walks'],c['ticks'])==(63,56533),'Changed coverage')
        check(c['features_nonzero']==sum(data['feature_nonzero'].values()),'Feature counts')
        check(c['enabled']==c['js_enabled'] and all(v==0 for k,v in c.items() if k.endswith('_diff')),
              'Disagreement in '+mode)


def main():
    src = version()
    doc = read('weights')
    check(read('fit')['source']['weights.json']==src['weights.json'],'Unexpected weights')
    cases = {}
    with pipe(doc) as send:
        for mode in ('synthetic',*MODES):
            rows = [synthetic()] if mode=='synthetic' else walks(mode)
            data = run(rows,doc,send)
            cases[mode] = data
            c = data['counts']
            print(mode,c['ticks'],c['enabled'],data['max_abs'],
                  {k:v for k,v in c.items() if k.endswith('_diff') and v},flush=True)
    check(version()==src,'Sources changed during replay')
    report = dict(source=src,tolerance=ATOL,threshold=doc['threshold'],cases=cases)
    save('gate_check',report)
    verify(report)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
