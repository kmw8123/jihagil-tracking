"""Rebuild one fixed forest, test it in Node over pipes and optionally write a local binary."""
import argparse
import base64
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from . import experiment as a

HERE = a.HERE
REPORT = HERE/'portable.json'
SOURCES = ('export.py','portable.mjs','portable_check.mjs','report.json','experiment.py',
           '../vertical_modes/prepare.py')


def source():
    return {k:hashlib.sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            for k in SOURCES}


def package(model):
    """Little-endian array package. Only numeric decision data, no object deserialization."""
    a.require(model.n_features_in_==36 and len(model.estimators_)==128 and
              np.array_equal(model.classes_,np.arange(5)), 'Wrong forest')
    trees = [v.tree_ for v in model.estimators_]
    sizes = [t.node_count for t in trees]
    roots = np.cumsum([0]+sizes[:-1]).astype('<u4')
    n = sum(sizes)
    a.require(128<=n<2**24, 'Unsupported tree count')
    words = np.empty(n,dtype='<u4')
    limits = np.zeros(n,dtype='<f8')
    probs = []
    leaves = 0
    for root,tree in zip(roots.tolist(),trees,strict=True):
        branch = tree.children_left >= 0
        u = np.flatnonzero(branch)
        v = np.flatnonzero(~branch)
        leaves += len(v)
        a.require(np.array_equal(tree.children_left[u],u+1)
                  and np.all((tree.feature[u]>=0)&(tree.feature[u]<36))
                  and np.all(tree.children_right[u]>u+1)
                  and np.all(tree.children_right[u]<tree.node_count)
                  and np.isfinite(tree.threshold[u]).all(), 'Unexpected node order')
        words[root+u] = (tree.feature[u]<<24) | (tree.children_right[u]+root)
        limits[root+u] = tree.threshold[u]
        words[root+v] = 36<<24
        probs.append(tree.value[v,0])
    p,inverse = np.unique(np.vstack(probs),axis=0,return_inverse=True)
    a.require(np.isfinite(p).all() and np.min(p)>=0 and np.max(p)<=1 and
              np.allclose(p.sum(axis=1),1.,atol=1.e-10,rtol=0.), 'Invalid leaves')
    words[words==(36<<24)] |= inverse.reshape(-1).astype('<u4')
    head = struct.pack('<8I',0x3150474a,1,len(trees),n,leaves,len(p),36,5)
    blob = b''.join((head,roots.tobytes(),words.tobytes(),limits.tobytes(),p.astype('<f8').tobytes()))
    a.require(len(blob)<=16777216, 'Package too large')
    info = dict(bytes=len(blob),nodes=n,leaves=leaves,unique_outputs=len(p),
                sha256=hashlib.sha256(blob).hexdigest())
    return blob,info


def encode(x):
    raw = x if isinstance(x,bytes) else np.asarray(x,dtype='<f8').tobytes()
    return base64.b64encode(raw).decode('ascii')


@contextmanager
def node(blob,info):
    with subprocess.Popen(['node',str(HERE/'portable_check.mjs')],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
        def call(**msg):
            proc.stdin.write((json.dumps(msg)+'\n').encode('ascii'))
            proc.stdin.flush()
            line = proc.stdout.readline()
            a.require(bool(line),'No response from Node')
            return json.loads(line)
        try:
            a.require(call(blob=encode(blob),sha256=info['sha256']) is True,'Load failed')
            yield call
        finally:
            proc.stdin.close()
            if proc.poll() is None:
                proc.wait(timeout=30)
        a.require(proc.returncode==0,'Node exited abnormally')


def score(model,features,y,activity,ref,items):
    x = np.array([r[0] for r in items],float)
    a.require(x.shape==features.shape and np.isfinite(x).all(),'Bad features')
    results = {}
    for idx,mode in enumerate(('full','masked'),1):
        received = np.array([r[idx] for r in items],float)
        a.require(received.shape==(len(x),6) and np.isfinite(received).all()
                  and np.isin(received[:,0],np.arange(6)).all(),'Bad scores')
        output = received[:,0].astype(int)
        original = features if mode=='full' else a.mask(features)
        replay = x if mode=='full' else a.mask(x)
        expected = a.predict(model,original)
        px = model.predict_proba(replay)
        py = model.predict_proba(original)
        actual = received[:,1:]
        a.require(np.array_equal(output,a.predict(model,replay)) and
                  np.allclose(actual,px,atol=1.e-12,rtol=0.),'JavaScript forest mismatch')
        summary = a.tally(y,output,activity)
        a.require(a.tally(y,expected,activity)==ref[mode],'Previous evaluation changed')
        results[mode] = dict(disagreements=int(np.sum(expected!=output)),
                             max_model_delta=float(np.max(np.abs(actual-px))),
                             max_delta=float(np.max(np.abs(actual-py))),
                             counts=summary)
    return dict(records=len(x),max_feature_delta=float(np.max(np.abs(features-x))),
                changed_float32_rows=int(np.any(features.astype('f')!=x.astype('f'),axis=1).sum()),
                results=results)


def sensors(subjects,trials,call):
    from vertical_modes import prepare as prep
    a.require(prep.sha(prep.ARCHIVE)==prep.OFFICIAL,'Different AICOS archive')
    keys = list(zip(subjects,trials,strict=True))
    choices = {key:[] for key in keys}
    a.require(len(choices)==len(keys)==943,'Changed development cohort')
    results = []
    with ZipFile(prep.ARCHIVE) as z:
        for file in z.namelist():
            if not file.endswith('/Accelerometer.txt'):
                continue
            _,person,trial,unit,_ = file.split('/')
            if (person,trial) not in choices or re.fullmatch(r'W[0-9]+',unit.split('_')[0]):
                continue
            root = file.rsplit('/',1)[0]
            choices[person,trial].append((root+'/Barometer.txt' in z.NameToInfo,
                                         root+'/Gyroscope.txt' in z.NameToInfo,root))
        for j,key in enumerate(keys):
            root = max(choices[key])[2]
            packet = {short:encode(prep.read_sensor(z,root+'/'+name+'.txt',width))
                      for short,name,width in (('a','Accelerometer',4),('g','Gyroscope',4),
                                               ('p','Barometer',2))}
            results.extend(call(**packet))
            if (j+1)%200==0:
                print('Sensor replay',j+1,flush=True)
    return results,prep.OFFICIAL


def build(raw=False):
    src = source()
    ref = json.loads((HERE/'report.json').read_text('utf8'))
    a.require(ref['source']==a.version() and ref['inputs']==a.INPUTS,'Unlocked study')
    groups = a.assignment()
    x,y,s,_ = a.rows('train',groups)
    forest,meta = a.fit('augmented',x,y)
    a.require(meta==ref['models']['augmented'],'Different training weights')
    blob,info = package(forest)
    q,t,w,activity = a.rows('validation',groups)
    a.require(set(s).isdisjoint(w),'Subject overlap')
    counts = ref['groups']['all']['scores']['augmented']
    doc = dict(source=src,forest=meta,package=info,participants=len(set(w)))
    with node(blob,info) as call:
        items = call(frame=encode(q))
        doc['features'] = score(forest,q,t,activity,counts,items)
        a.require(not doc['features']['max_feature_delta'] and
                  all(not d['disagreements'] for d in doc['features']['results'].values()),
                  'Feature parity failed')
        if raw:
            import io
            with np.load(io.BytesIO(a.original('validation')),allow_pickle=False) as f:
                np.testing.assert_array_equal(w,f['subject'])
                trials = f['activity']
            items,archive = sensors(w,trials,call)
            doc['archive'] = archive
            doc['sensors'] = score(forest,q,t,activity,counts,items)
    a.require(src==source(),'Inputs changed')
    return blob,doc


def write_weights(path,blob):
    file = Path(path).resolve()
    a.require(HERE.parent not in file.parents and not file.exists(),'Use a new file outside Git')
    with file.open('xb') as f:
        f.write(blob)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sensors',action='store_true')
    parser.add_argument('--record',action='store_true')
    parser.add_argument('--write',type=Path)
    opts = parser.parse_args()
    if opts.record:
        a.require(opts.sensors and not REPORT.exists() and not opts.write,'Fresh sensor report only')
    with threadpool_limits(limits=1):
        blob,doc = build(opts.sensors)
    if opts.record:
        with REPORT.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(doc,allow_nan=False,indent=2)+'\n')
    else:
        ref = json.loads(REPORT.read_text('utf8'))
        a.require(all(ref[k]==v for k,v in doc.items()),'Different package or scores')
    if opts.write:
        write_weights(opts.write,blob)
    print(doc['package'])
    for key in ('features','sensors'):
        if key in doc:
            r=doc[key]
            print(key,r['records'],r['max_feature_delta'],r['changed_float32_rows'],
                  [(m,q['disagreements'],q['max_model_delta'],q['max_delta'])
                   for m,q in r['results'].items()])


if __name__=='__main__':
    main()
